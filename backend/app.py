"""
Flask REST API Backend — Pancreatic Tumour Detection System
Run from backend/: python app.py
"""

import os
import sys
import io
import uuid
import logging
import time
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

try:
    from dotenv import load_dotenv
    load_dotenv(BASE_DIR / ".env")
except ImportError:
    pass

# ── Import pipeline & DB ──────────────────────────────────────────────────────
from inference.predict_pipeline import initialize_models, predict
from database.db import (
    insert_scan, get_all_scans, get_scan_by_id, get_dashboard_stats
)
from clinical_service import enrich_result, enrich_result_core
from llm.clinical_assistant import get_llm_status
from rag.retriever import ensure_rag_index_ready, initialize_retrieval
from recommendation.hospital_finder import (
    find_hospitals, geocode_city, get_hospital_search_status, reverse_geocode
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)
_REPORT_RESULT_CACHE = OrderedDict()
_REPORT_CACHE_LOCK = threading.Lock()
_REPORT_CACHE_LIMIT = 8
_ANALYSIS_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="scan-analysis")
_CLINICAL_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="clinical-enrichment")
_ANALYSIS_JOBS = OrderedDict()
_ANALYSIS_JOBS_LOCK = threading.Lock()
_ANALYSIS_JOB_LIMIT = 20
_ANALYSIS_CAPACITY = threading.BoundedSemaphore(4)

_SERVICE_INIT_LOCK = threading.Lock()
_STARTUP_THREAD_LOCK = threading.Lock()
_STARTUP_THREAD = None
_SERVICES_INITIALIZED = False
_SERVICE_STATE = {
    "initializing": False,
    "models": {"cnn": False, "swin": False, "nnunet": False},
    "rag": {"documents": 0, "faiss": False},
}
_PLACEHOLDER_SECRETS = {
    "",
    "change-this-to-a-random-secret",
    "change-me",
    "replace-me",
    "your-secret-key",
    "secret",
    "dev",
}


def _resolve_dir(env_key: str, default_rel: str) -> Path:
    raw = os.getenv(env_key, "").strip()
    if not raw:
        return BASE_DIR / default_rel
    candidate = Path(raw)
    return candidate if candidate.is_absolute() else (BASE_DIR / candidate)


# ── App & Environment Config ──────────────────────────────────────────────────
UPLOAD_DIR = _resolve_dir("UPLOAD_DIR", "uploads")
RESULTS_DIR = _resolve_dir("RESULTS_DIR", "results")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED = {
    ext.strip().lower()
    for ext in os.getenv("ALLOWED_EXTENSIONS", ".dcm,.nii,.gz,.png,.jpg,.jpeg").split(",")
    if ext.strip()
}
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "50"))
MAX_UPLOAD_BYTES = int(MAX_UPLOAD_MB * 1024 * 1024)
FLASK_DEBUG = os.getenv("FLASK_DEBUG", "0").lower() in ("1", "true", "yes")
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "5000"))

cors_raw = (
    os.getenv("CORS_ORIGINS")
    or os.getenv("CORS_ALLOWED_ORIGINS")
    or "http://localhost:5001,http://127.0.0.1:5001"
)
if cors_raw.strip() == "*":
    if not FLASK_DEBUG and "unittest" not in sys.modules and "pytest" not in sys.modules:
        logger.warning("CORS wildcard '*' configured while FLASK_DEBUG is off; restrict CORS_ORIGINS in production.")
    CORS_ALLOWED_ORIGINS = "*"
else:
    CORS_ALLOWED_ORIGINS = [origin.strip() for origin in cors_raw.split(",") if origin.strip()] or [
        "http://localhost:5001",
        "http://127.0.0.1:5001",
    ]


def _load_secret_key() -> str:
    secret = os.getenv("SECRET_KEY", "").strip()
    is_test = (
        os.getenv("TESTING", "").lower() in ("1", "true", "yes")
        or "unittest" in sys.modules
        or "pytest" in sys.modules
    )
    if secret and secret.lower() not in _PLACEHOLDER_SECRETS:
        return secret
    if FLASK_DEBUG or is_test:
        return secret or os.urandom(32).hex()
    raise RuntimeError(
        "SECRET_KEY environment variable must be set to a strong non-placeholder value in production (FLASK_DEBUG=0)."
    )


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
app.secret_key = _load_secret_key()

CORS(
    app,
    resources={
        r"/api/*": {"origins": CORS_ALLOWED_ORIGINS},
        r"/health": {"origins": CORS_ALLOWED_ORIGINS},
    },
)


def _run_startup_initialization() -> dict:
    """Execute one-time ML model loading and RAG readiness checks safely."""
    global _SERVICES_INITIALIZED, _SERVICE_STATE
    with _SERVICE_INIT_LOCK:
        if _SERVICES_INITIALIZED:
            return dict(_SERVICE_STATE)
        started = time.perf_counter()
        _SERVICE_STATE["initializing"] = True

        try:
            model_state = initialize_models()
        except Exception as exc:
            logger.error("Model startup initialization failed; degraded mode active: %s", exc)
            model_state = {"cnn": False, "swin": False, "nnunet": False}

        rag_started = time.perf_counter()
        try:
            rag_state = ensure_rag_index_ready()
        except Exception as exc:
            logger.warning("RAG startup initialization failed; continuing without index: %s", exc)
            rag_state = {"documents": 0, "faiss": False, "method": "keyword"}

        logger.info(
            "PERF stage=RAG Initialization duration_s=%.4f documents=%s faiss=%s",
            time.perf_counter() - rag_started,
            rag_state.get("documents", 0),
            rag_state.get("faiss", False),
        )
        logger.info(
            "Startup services initialized in %.4fs (models=%s)",
            time.perf_counter() - started,
            model_state,
        )
        _SERVICE_STATE = {
            "initializing": False,
            "models": model_state,
            "rag": rag_state,
        }
        _SERVICES_INITIALIZED = True
        return dict(_SERVICE_STATE)


def initialize_backend_services(background: bool = False) -> dict:
    """Load ML models and RAG index once per backend process (optionally in background)."""
    global _STARTUP_THREAD
    if _SERVICES_INITIALIZED:
        return dict(_SERVICE_STATE)
    if not background:
        return _run_startup_initialization()

    with _STARTUP_THREAD_LOCK:
        if _SERVICES_INITIALIZED:
            return dict(_SERVICE_STATE)
        if _STARTUP_THREAD is None or not _STARTUP_THREAD.is_alive():
            _SERVICE_STATE["initializing"] = True
            _STARTUP_THREAD = threading.Thread(
                target=_run_startup_initialization,
                name="startup-initializer",
                daemon=True,
            )
            _STARTUP_THREAD.start()
    return dict(_SERVICE_STATE)


def allowed(filename: str) -> bool:
    lower = (filename or "").lower()
    if lower.endswith(".nii.gz"):
        return ".gz" in ALLOWED or ".nii" in ALLOWED or ".nii.gz" in ALLOWED
    return Path(lower).suffix in ALLOWED


def _validate_upload():
    """Validate uploaded scan file presence, extension, emptiness, and size limit."""
    if "file" not in request.files:
        return None, None, (jsonify({"status": "error", "error": "No file in request."}), 400)
    file = request.files["file"]
    if not file or not file.filename:
        return None, None, (jsonify({"status": "error", "error": "No file selected."}), 400)
    if not allowed(file.filename):
        allowed_list = ", ".join(sorted(ALLOWED))
        return None, None, (jsonify({
            "status": "error",
            "error": f"Unsupported file format. Allowed formats: {allowed_list}",
        }), 400)
    file_bytes = file.read()
    if not file_bytes:
        return None, None, (jsonify({"status": "error", "error": "Uploaded file is empty."}), 400)
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        return None, None, (jsonify({
            "status": "error",
            "error": f"Uploaded file exceeds maximum allowed size ({MAX_UPLOAD_MB:g} MB).",
        }), 413)
    return file, file_bytes, None


def _safe_float(value):
    if value in (None, "", "null"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _location_from_request(request_obj, payload: dict | None = None):
    source = payload if payload is not None else request_obj.form
    city = (source.get("city") or "").strip() or None
    lat = _safe_float(source.get("latitude"))
    lon = _safe_float(source.get("longitude"))
    state = (source.get("state") or "").strip() or None
    country = (source.get("country") or "").strip() or None
    speciality = (source.get("speciality") or "Oncology").strip() or "Oncology"
    if (lat is None or lon is None) and city:
        geo = geocode_city(city)
        if geo:
            lat = geo.get("latitude")
            lon = geo.get("longitude")
            state = state or geo.get("state")
            country = country or geo.get("country")
            city = geo.get("city") or city
    return {
        "city": city,
        "state": state,
        "country": country,
        "speciality": speciality,
        "latitude": lat,
        "longitude": lon,
    }


def _stored_image_ref(image_path: Path) -> str:
    """Return a relative path under UPLOAD_DIR (never an absolute OS user path)."""
    try:
        return image_path.resolve().relative_to(UPLOAD_DIR.resolve()).as_posix()
    except Exception:
        return image_path.name


def _sanitize_stored_coord(value):
    val = _safe_float(value)
    if val is None:
        return None
    store_precise = os.getenv("STORE_PRECISE_LOCATION", "false").strip().lower() in ("1", "true", "yes")
    return val if store_precise else round(val, 2)


def _persist_scan_result(result: dict, filename: str, image_path: Path, location: dict) -> tuple[str, float]:
    started = time.perf_counter()
    stored_ref = _stored_image_ref(image_path)
    result["image_path"] = stored_ref
    cg = result.get("clinical_guidance") or {}
    follow_up_items = (
        result.get("follow_up_guidance")
        or result.get("follow_up_recommendations")
        or cg.get("follow_up_recommendations")
        or []
    )
    lat = _sanitize_stored_coord(location.get("latitude"))
    lon = _sanitize_stored_coord(location.get("longitude"))
    if isinstance(result.get("location_metadata"), dict):
        result["location_metadata"]["latitude"] = lat
        result["location_metadata"]["longitude"] = lon

    scan = insert_scan(
        filename=filename,
        prediction=result["prediction"],
        confidence=result["confidence"],
        tumour_pixels=result["tumour_pixels"],
        image_path=stored_ref,
        risk_level=result.get("risk_level"),
        ai_summary=result.get("ai_summary"),
        precautions=result.get("precautions"),
        recommended_hospitals=result.get("recommended_hospitals"),
        clinical_guidance=cg,
        risk_assessment=result.get("risk_assessment"),
        explainability=result.get("explainability"),
        rag_sources=result.get("rag_sources"),
        confidence_interpretation=result.get("confidence_interpretation"),
        follow_up_guidance=follow_up_items,
        latitude=lat,
        longitude=lon,
        city=location.get("city"),
        state=location.get("state"),
        country=location.get("country"),
    )
    scan_id = scan.get("id", "N/A")
    result["scan_id"] = scan_id
    duration = round(time.perf_counter() - started, 4)
    result.setdefault("timings", {})["Database Save"] = duration
    logger.info("PERF stage=Database Save duration_s=%.4f", duration)
    if scan_id != "N/A":
        with _REPORT_CACHE_LOCK:
            _REPORT_RESULT_CACHE[scan_id] = dict(result)
            _REPORT_RESULT_CACHE.move_to_end(scan_id)
            while len(_REPORT_RESULT_CACHE) > _REPORT_CACHE_LIMIT:
                _REPORT_RESULT_CACHE.popitem(last=False)
    return scan_id, duration


def _perform_analysis(file_bytes: bytes, filename: str, image_path: Path, location: dict,
                      upload_duration: float, request_started: float, progress_callback=None,
                      defer_external: bool = False, defer_database: bool = False) -> dict:
    def progress(stage, status="started", duration_s=None):
        if progress_callback:
            progress_callback({"stage": stage, "status": status, "duration_s": duration_s})

    progress("AI Image Analysis")
    result = predict(file_bytes, filename, progress_callback=progress)
    progress("Clinical Enrichment")
    try:
        if defer_external:
            result = enrich_result_core(result, location)
        else:
            result = enrich_result(result, location, progress_callback=progress)
    except Exception as exc:
        logger.warning("Clinical enrichment failed; returning scan result: %s", exc)

    timings = dict(result.get("timings") or {})
    timings["File Upload"] = round(upload_duration, 4)
    if defer_database:
        result["scan_id"] = None
        result["database_status"] = "pending"
    else:
        progress("Database Save")
        try:
            _persist_scan_result(result, filename, image_path, location)
            result["database_status"] = "saved"
        except Exception as exc:
            logger.warning("DB insert failed: %s", exc)
            result["scan_id"] = "N/A"
            result["database_status"] = "unavailable"
        progress("Database Save", "completed", result.get("timings", {}).get("Database Save", 0.0))

    result["filename"] = filename
    timings["Total Request"] = round(time.perf_counter() - request_started, 4)
    result["timings"] = timings
    logger.info("PERF stage=Total Request duration_s=%.4f", timings["Total Request"])
    slowest = sorted(
        ((stage, duration) for stage, duration in timings.items() if stage != "Total Request"),
        key=lambda item: item[1], reverse=True,
    )[:5]
    logger.info("PERF summary total_s=%.4f slowest_stages=%s", timings["Total Request"], slowest)
    return result


def _run_deferred_enrichment(job_id: str, result: dict, filename: str, image_path: Path, location: dict):
    started = time.perf_counter()
    enriched = dict(result)
    try:
        enriched = enrich_result(enriched, location)
        enriched["hospital_search_status"] = "completed" if enriched.get("recommended_hospitals") else "unavailable"
        enriched["clinical_enrichment_status"] = "completed"
    except Exception as exc:
        logger.exception("Deferred clinical enrichment failed for job %s: %s", job_id, exc)
        enriched["recommended_hospitals"] = []
        enriched["hospital_search_status"] = "unavailable"
        enriched["hospital_search_warning"] = "Hospital recommendations are temporarily unavailable.\nDiagnostic analysis remains unaffected."
        enriched["clinical_enrichment_status"] = "failed"

    with _ANALYSIS_JOBS_LOCK:
        job = _ANALYSIS_JOBS.get(job_id)
        if job is not None:
            job.update({
                "result": dict(enriched),
                "clinical_status": enriched.get("clinical_enrichment_status"),
                "database_status": "saving",
                "updated_at": time.time(),
            })

    try:
        enriched["database_status"] = "saving"
        _persist_scan_result(enriched, filename, image_path, location)
        enriched["database_status"] = "saved"
    except Exception as exc:
        logger.exception("Deferred database save failed for job %s: %s", job_id, exc)
        enriched["scan_id"] = "N/A"
        enriched["database_status"] = "unavailable"

    timings = dict(enriched.get("timings") or {})
    timings["Deferred Clinical Enrichment"] = round(time.perf_counter() - started, 4)
    enriched["timings"] = timings
    logger.info("PERF timing report scan=%s stages=%s", job_id, sorted(timings.items()))
    slowest = sorted(timings.items(), key=lambda item: item[1], reverse=True)[:5]
    logger.info("PERF summary scan=%s slowest_five=%s", job_id, slowest)
    with _ANALYSIS_JOBS_LOCK:
        job = _ANALYSIS_JOBS.get(job_id)
        if job is not None:
            job.update({
                "result": enriched,
                "timings": timings,
                "clinical_status": enriched.get("clinical_enrichment_status"),
                "database_status": enriched.get("database_status"),
                "updated_at": time.time(),
            })


def _update_analysis_job(job_id: str, update: dict):
    with _ANALYSIS_JOBS_LOCK:
        job = _ANALYSIS_JOBS.get(job_id)
        if job is None:
            return
        job["stage"] = update.get("stage", job.get("stage"))
        job["stage_status"] = update.get("status", "running")
        if update.get("status") == "started":
            job["stage_started_at"] = time.time()
        if update.get("duration_s") is not None:
            job.setdefault("timings", {})[job["stage"]] = update["duration_s"]
        job["updated_at"] = time.time()


def _run_analysis_job(job_id: str, file_bytes: bytes, filename: str, image_path: Path,
                      location: dict, upload_duration: float, request_started: float):
    with _ANALYSIS_JOBS_LOCK:
        if job_id in _ANALYSIS_JOBS:
            _ANALYSIS_JOBS[job_id].update({"status": "running", "stage": "Starting", "stage_status": "started"})
    try:
        result = _perform_analysis(
            file_bytes, filename, image_path, location, upload_duration, request_started,
            progress_callback=lambda update: _update_analysis_job(job_id, update),
            defer_external=True,
            defer_database=True,
        )
        with _ANALYSIS_JOBS_LOCK:
            if job_id in _ANALYSIS_JOBS:
                _ANALYSIS_JOBS[job_id].update({
                    "status": "completed", "stage": "Diagnosis Ready", "stage_status": "completed",
                    "clinical_status": "pending", "database_status": "pending",
                    "result": result, "timings": result.get("timings", {}),
                })
        _CLINICAL_EXECUTOR.submit(_run_deferred_enrichment, job_id, result, filename, image_path, location)
    except Exception as exc:
        logger.exception("Background analysis failed for job %s", job_id)
        with _ANALYSIS_JOBS_LOCK:
            if job_id in _ANALYSIS_JOBS:
                _ANALYSIS_JOBS[job_id].update({"status": "failed", "stage": "Failed", "error": str(exc)})
    finally:
        _ANALYSIS_CAPACITY.release()


# ── REST API ──────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
@app.route("/health", methods=["GET"])
def health():
    state = dict(_SERVICE_STATE)
    models = dict(state.get("models") or {})
    return jsonify({
        "status": "ok",
        "service": "pancreatic-tumor-detection-backend",
        "initialized": _SERVICES_INITIALIZED,
        "initializing": bool(state.get("initializing", False)),
        "models_ready": bool(models) and all(models.values()),
        "models": models,
        "rag": dict(state.get("rag") or {}),
        "llm": get_llm_status(),
    }), 200


@app.route("/api/analysis", methods=["POST"])
def start_analysis():
    request_started = time.perf_counter()
    file, file_bytes, err = _validate_upload()
    if err is not None:
        return err
    if not _ANALYSIS_CAPACITY.acquire(blocking=False):
        return jsonify({"status": "error", "error": "Analysis capacity is full. Please retry shortly."}), 503

    try:
        safe_name = secure_filename(file.filename)
        saved_name = f"{uuid.uuid4().hex[:10]}_{safe_name}"
        image_path = UPLOAD_DIR / saved_name
        upload_started = time.perf_counter()
        with open(image_path, "wb") as handle:
            handle.write(file_bytes)
        upload_duration = time.perf_counter() - upload_started
        logger.info("PERF stage=File Upload duration_s=%.4f bytes=%s", upload_duration, len(file_bytes))

        job_id = uuid.uuid4().hex
        with _ANALYSIS_JOBS_LOCK:
            _ANALYSIS_JOBS[job_id] = {
                "status": "queued", "stage": "Queued", "stage_status": "started",
                "started_at": time.time(), "updated_at": time.time(), "timings": {},
            }
            _ANALYSIS_JOBS.move_to_end(job_id)
            while len(_ANALYSIS_JOBS) > _ANALYSIS_JOB_LIMIT:
                _ANALYSIS_JOBS.popitem(last=False)

        location = _location_from_request(request)
        _ANALYSIS_EXECUTOR.submit(
            _run_analysis_job, job_id, file_bytes, file.filename, image_path,
            location, upload_duration, request_started,
        )
        return jsonify({"job_id": job_id, "status": "queued"}), 202
    except Exception:
        _ANALYSIS_CAPACITY.release()
        raise


@app.route("/api/analysis/<job_id>", methods=["GET"])
def get_analysis_status(job_id: str):
    render_started = time.perf_counter()
    with _ANALYSIS_JOBS_LOCK:
        job = _ANALYSIS_JOBS.get(job_id)
        if job is None:
            return jsonify({"status": "error", "error": "Analysis job not found or expired"}), 404
        response = dict(job)
        response["timings"] = dict(job.get("timings") or {})
    if response.get("clinical_status") == "pending" and response.get("result"):
        result = dict(response["result"])
        location = result.get("location_metadata") or {}
        hospital_status = get_hospital_search_status(location.get("latitude"), location.get("longitude"))
        if hospital_status:
            result.update({
                "recommended_hospitals": hospital_status.get("provisional_hospitals", result.get("recommended_hospitals", [])),
                "hospital_search_status": hospital_status.get("hospital_search_status", "searching"),
                "hospital_search_warning": hospital_status.get("warning") or "Hospital recommendations are loading separately.",
                "hospital_search_radius_km": hospital_status.get("search_radius_km"),
                "hospital_search_metrics": hospital_status,
            })
            response["result"] = result
    response_obj = jsonify(response)
    if response.get("status") == "completed":
        duration = time.perf_counter() - render_started
        logger.info("PERF stage=Final Response Rendering duration_s=%.4f", duration)
        response_obj.headers["Server-Timing"] = f"response;dur={duration * 1000:.2f}"
    return response_obj


@app.route("/api/analysis/<job_id>/report", methods=["GET"])
def api_analysis_report(job_id: str):
    with _ANALYSIS_JOBS_LOCK:
        job = _ANALYSIS_JOBS.get(job_id)
        result = dict(job.get("result") or {}) if job else {}
    if not result:
        return jsonify({"status": "error", "error": "Analysis report is not ready yet."}), 409

    scan_data = {
        "id": result.get("scan_id") or job_id,
        "filename": result.get("filename", "analysis"),
        "prediction": result.get("prediction", "N/A"),
        "confidence": result.get("confidence", 0),
        "tumour_pixels": result.get("tumour_pixels", 0),
        "image_path": result.get("image_path", ""),
    }
    pdf_started = time.perf_counter()
    try:
        from utils.pdf_report import generate_pdf_report

        pdf = generate_pdf_report(scan_data, result)
        logger.info("PERF stage=PDF Report Generation duration_s=%.4f source=analysis_job", time.perf_counter() - pdf_started)
        return send_file(
            io.BytesIO(pdf),
            mimetype="application/pdf",
            as_attachment=True,
            download_name=f"report_scan_{scan_data['id']}.pdf",
        )
    except Exception as exc:
        logger.exception("PDF generation failed for analysis job %s: %s", job_id, exc)
        return jsonify({"status": "error", "error": "PDF generation failed."}), 500


@app.route("/api/predict", methods=["POST"])
def api_predict():
    request_started = time.perf_counter()
    file, file_bytes, err = _validate_upload()
    if err is not None:
        return err

    safe_name = secure_filename(file.filename)
    saved_name = f"{uuid.uuid4().hex[:10]}_{safe_name}"
    image_path = UPLOAD_DIR / saved_name
    upload_started = time.perf_counter()
    with open(image_path, "wb") as handle:
        handle.write(file_bytes)
    upload_duration = time.perf_counter() - upload_started
    logger.info("PERF stage=File Upload duration_s=%.4f bytes=%s", upload_duration, len(file_bytes))

    location = _location_from_request(request)
    try:
        result = _perform_analysis(
            file_bytes=file_bytes,
            filename=file.filename,
            image_path=image_path,
            location=location,
            upload_duration=upload_duration,
            request_started=request_started,
            defer_external=False,
            defer_database=False,
        )
    except ValueError as exc:
        return jsonify({"status": "error", "error": f"Invalid or unreadable image file: {exc}"}), 400
    except Exception as exc:
        logger.exception("Prediction failed")
        return jsonify({"status": "error", "error": f"Analysis failed: {exc}"}), 500

    return jsonify({
        "status": "success",
        "success": True,
        "result": result,
        "scan_id": result.get("scan_id"),
        "prediction": result.get("prediction"),
        "confidence": result.get("confidence"),
        "confidence_pct": result.get("confidence_pct"),
        "risk_level": result.get("risk_level"),
        "ai_summary": result.get("ai_summary"),
        "explanation": result.get("explainability"),
        "explainability": result.get("explainability"),
        "precautions": result.get("precautions"),
        "follow_up_recommendations": result.get("follow_up_recommendations"),
        "recommended_hospitals": result.get("recommended_hospitals"),
    })


@app.route("/api/hospitals", methods=["GET", "POST"])
def api_hospitals():
    if request.method == "POST":
        payload = request.get_json(silent=True) or {}
    else:
        payload = request.args.to_dict()

    location = _location_from_request(request, payload=payload)
    lat = location.get("latitude")
    lon = location.get("longitude")
    city = location.get("city")
    state = location.get("state")
    speciality = location.get("speciality") or "Oncology"
    try:
        limit = max(1, min(20, int(payload.get("limit", 5))))
    except (TypeError, ValueError):
        limit = 5

    if lat is None or lon is None:
        return jsonify({
            "status": "error",
            "error": "Latitude and longitude or a valid city are required for hospital search.",
            "hospitals": [],
        }), 400

    hospitals = find_hospitals(
        city=city or "",
        speciality=speciality,
        limit=limit,
        latitude=lat,
        longitude=lon,
        state=state,
        use_fallback=True,
    )
    search_status = get_hospital_search_status(lat, lon)
    return jsonify({
        "status": "success",
        "hospitals": hospitals,
        "recommended_hospitals": hospitals,
        "count": len(hospitals),
        "location": location,
        "search_status": search_status,
    })


@app.route("/api/location", methods=["POST"])
def api_location():
    data = request.get_json(silent=True) or {}
    latitude = _safe_float(data.get("latitude"))
    longitude = _safe_float(data.get("longitude"))
    city = (data.get("city") or "").strip()
    if latitude is None or longitude is None:
        if city:
            geo = geocode_city(city)
            if geo:
                return jsonify({"location": geo})
        return jsonify({"status": "error", "error": "Latitude and longitude or a valid city are required."}), 400
    metadata = reverse_geocode(latitude=latitude, longitude=longitude, city=city)
    return jsonify({"location": metadata})


@app.route("/api/history", methods=["GET"])
def api_history():
    scans = get_all_scans()
    return jsonify({"scans": scans, "total": len(scans)})


@app.route("/api/scan/<int:scan_id>", methods=["GET"])
def api_scan(scan_id):
    scan = get_scan_by_id(scan_id)
    if not scan:
        return jsonify({"status": "error", "error": "Not found"}), 404
    return jsonify(scan)


@app.route("/api/stats", methods=["GET"])
def api_stats():
    return jsonify(get_dashboard_stats())


@app.route("/api/report/explanation", methods=["GET"])
def api_report_explanation():
    try:
        from generate_explanation_pdf import generate_explanation_pdf_bytes
        pdf = generate_explanation_pdf_bytes()
        return send_file(
            io.BytesIO(pdf),
            mimetype="application/pdf",
            as_attachment=True,
            download_name="project_explanation.pdf",
        )
    except Exception as exc:
        logger.exception("Explanation PDF generation failed: %s", exc)
        return jsonify({"status": "error", "error": f"PDF generation failed: {exc}"}), 500


@app.route("/api/report/steps", methods=["GET"])
def api_report_steps():
    try:
        from generate_steps_pdf import generate_steps_pdf_bytes
        pdf = generate_steps_pdf_bytes()
        return send_file(
            io.BytesIO(pdf),
            mimetype="application/pdf",
            as_attachment=True,
            download_name="upload_steps_explained.pdf",
        )
    except Exception as exc:
        logger.exception("Steps PDF generation failed: %s", exc)
        return jsonify({"status": "error", "error": f"PDF generation failed: {exc}"}), 500


@app.route("/api/report/<int:scan_id>", methods=["GET"])
def api_report(scan_id):
    database_started = time.perf_counter()
    scan = get_scan_by_id(scan_id)
    logger.info("PERF stage=Database Read duration_s=%.4f operation=get_scan_by_id", time.perf_counter() - database_started)
    if not scan:
        return jsonify({"status": "error", "error": "Scan not found"}), 404
    try:
        with _REPORT_CACHE_LOCK:
            report_result = dict(_REPORT_RESULT_CACHE.get(scan_id, {}))
        from utils.pdf_report import generate_pdf_report
        mock_result = {
            "prediction":     scan.get("prediction", "N/A"),
            "confidence_pct": round(float(scan.get("confidence", 0)) * 100, 1),
            "tumour_pixels":  scan.get("tumour_pixels", 0),
            "area_mm2":       0, "coverage_pct": 0,
            "elapsed_s":      0, "bbox": None,
            "risk_level": scan.get("risk_level", "Low"),
            "ai_summary": scan.get("ai_summary", ""),
            "precautions": scan.get("precautions", []),
            "recommended_hospitals": scan.get("recommended_hospitals", []),
            "location_metadata": {
                "city": scan.get("city"),
                "state": scan.get("state"),
                "country": scan.get("country"),
                "latitude": scan.get("latitude"),
                "longitude": scan.get("longitude"),
            },
        }
        mock_result.update(report_result)
        for key in (
            "risk_level", "ai_summary", "precautions", "recommended_hospitals",
            "clinical_guidance", "risk_assessment", "explainability",
            "rag_sources", "confidence_interpretation", "follow_up_guidance",
            "follow_up_recommendations", "risk_interpretation", "next_steps",
            "dietary_suggestions", "medical_disclaimer", "llm_provider",
            "llm_model", "llm_fallback_reason", "location_metadata",
            "segmentation_available", "segmentation_reason", "area_mm2", "coverage_pct"
        ):
            if scan.get(key) is not None:
                mock_result[key] = scan[key]
        pdf_started = time.perf_counter()
        pdf = generate_pdf_report(scan, mock_result)
        logger.info("PERF stage=PDF Report Generation duration_s=%.4f", time.perf_counter() - pdf_started)
        return send_file(io.BytesIO(pdf), mimetype="application/pdf",
                         as_attachment=True,
                         download_name=f"report_scan_{scan_id}.pdf")
    except Exception as exc:
        logger.exception(exc)
        return jsonify({"status": "error", "error": str(exc)}), 500


# ── JSON Error Handlers ───────────────────────────────────────────────────────

@app.errorhandler(404)
def not_found(e):
    return jsonify({"status": "error", "error": "Endpoint not found"}), 404


@app.errorhandler(405)
def method_not_allowed(e):
    return jsonify({"status": "error", "error": "Method not allowed"}), 405


@app.errorhandler(413)
def payload_too_large(e):
    return jsonify({
        "status": "error",
        "error": f"Uploaded file exceeds maximum allowed size ({MAX_UPLOAD_MB:g} MB).",
    }), 413


@app.errorhandler(500)
def server_error(e):
    return jsonify({"status": "error", "error": "Internal server error"}), 500


# ── Startup initialization (non-blocking daemon warmup; skipped under tests) ──
_RUNNING_TESTS = "unittest" in sys.modules or "pytest" in sys.modules
_PRELOAD_ON_STARTUP = os.getenv("PRELOAD_MODELS_ON_STARTUP", "true").lower() in ("1", "true", "yes")
if _PRELOAD_ON_STARTUP and not _RUNNING_TESTS:
    initialize_backend_services(background=True)


if __name__ == "__main__":
    logger.info("Starting PancreaAI Backend API on http://%s:%s", HOST, PORT)
    if _PRELOAD_ON_STARTUP:
        initialize_backend_services(background=True)
    app.run(host=HOST, port=PORT, debug=FLASK_DEBUG)
