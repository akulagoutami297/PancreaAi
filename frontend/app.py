"""
Thin Flask UI Server — Pancreatic Tumour Detection System
Communicates with the backend strictly over HTTP via API_BASE_URL.
Run from frontend/: python app.py
"""

from __future__ import annotations

import io
import logging
import os
import sys
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request, send_file

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

try:
    from dotenv import load_dotenv
    load_dotenv(BASE_DIR / ".env")
except ImportError:
    pass

from api_client import BackendAPIClient, BackendAPIError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "5001"))
FLASK_DEBUG = os.getenv("FLASK_DEBUG", "0").lower() in ("1", "true", "yes")
API_BASE_URL = (
    os.getenv("API_BASE_URL")
    or os.getenv("BACKEND_URL")
    or "http://127.0.0.1:5000"
).strip()
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "50"))
MAX_UPLOAD_BYTES = int(MAX_UPLOAD_MB * 1024 * 1024)
_PLACEHOLDER_SECRETS = {
    "",
    "change-this-to-a-random-secret",
    "change-me",
    "replace-me",
    "your-secret-key",
    "secret",
    "dev",
}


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


app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
app.secret_key = _load_secret_key()

api_client = BackendAPIClient(base_url=API_BASE_URL)


def _proxy_pdf(path: str, download_name: str):
    try:
        pdf_file = api_client.download_pdf(path, default_filename=download_name)
    except BackendAPIError as exc:
        if request.headers.get("Accept", "").startswith("application/json"):
            return jsonify({"status": "error", "error": exc.message}), exc.status_code
        return render_template(
            "error.html",
            code=exc.status_code,
            message=exc.message,
        ), exc.status_code

    return send_file(
        io.BytesIO(pdf_file.content),
        mimetype="application/pdf",
        as_attachment=True,
        download_name=download_name,
    )


def _error_json(exc: BackendAPIError):
    payload = dict(exc.payload) if exc.payload else {}
    payload.setdefault("status", "error")
    payload.setdefault("error", exc.message)
    return jsonify(payload), exc.status_code


# ── UI Pages ──────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/upload", methods=["GET"])
def upload():
    return render_template("upload.html")


@app.route("/history", methods=["GET"])
def history():
    try:
        data = api_client.get_history()
        scans = data.get("scans", [])
    except BackendAPIError as exc:
        logger.warning("Failed to fetch scan history: %s", exc.message)
        return render_template(
            "error.html",
            code=exc.status_code,
            message=f"Unable to load scan history: {exc.message}",
        ), exc.status_code
    return render_template("history.html", scans=scans)


@app.route("/dashboard", methods=["GET"])
def dashboard():
    try:
        stats = api_client.get_stats()
    except BackendAPIError as exc:
        logger.warning("Failed to fetch dashboard stats: %s", exc.message)
        return render_template(
            "error.html",
            code=exc.status_code,
            message=f"Unable to load dashboard analytics: {exc.message}",
        ), exc.status_code
    return render_template("dashboard.html", stats=stats)


@app.route("/health", methods=["GET"])
def health():
    try:
        backend_health = api_client.health()
        return jsonify({
            "status": "ok",
            "service": "pancreatic-tumor-detection-frontend",
            "backend": backend_health,
        }), 200
    except BackendAPIError as exc:
        return jsonify({
            "status": "degraded",
            "service": "pancreatic-tumor-detection-frontend",
            "backend_error": exc.message,
        }), exc.status_code


# ── Same-Origin HTTP Proxies to Backend API ───────────────────────────────────

@app.route("/api/predict", methods=["POST"])
def proxy_predict():
    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        return jsonify({"status": "error", "error": "No file selected."}), 400
    file_bytes = uploaded.read()
    if not file_bytes:
        return jsonify({"status": "error", "error": "Uploaded file is empty."}), 400
    try:
        data = api_client.predict(
            filename=uploaded.filename,
            file_bytes=file_bytes,
            content_type=uploaded.mimetype,
            form_data=request.form.to_dict(),
        )
        return jsonify(data), 200
    except BackendAPIError as exc:
        return _error_json(exc)


@app.route("/api/analysis", methods=["POST"])
def proxy_analysis():
    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        return jsonify({"status": "error", "error": "No file selected."}), 400
    file_bytes = uploaded.read()
    if not file_bytes:
        return jsonify({"status": "error", "error": "Uploaded file is empty."}), 400
    try:
        data = api_client.start_analysis(
            filename=uploaded.filename,
            file_bytes=file_bytes,
            content_type=uploaded.mimetype,
            form_data=request.form.to_dict(),
        )
        return jsonify(data), 202
    except BackendAPIError as exc:
        return _error_json(exc)


@app.route("/api/analysis/<job_id>", methods=["GET"])
def proxy_analysis_status(job_id: str):
    try:
        return jsonify(api_client.get_analysis_status(job_id)), 200
    except BackendAPIError as exc:
        return _error_json(exc)


@app.route("/api/analysis/<job_id>/report", methods=["GET"])
def proxy_analysis_report(job_id: str):
    return _proxy_pdf(f"/api/analysis/{job_id}/report", f"report_scan_{job_id}.pdf")


@app.route("/api/location", methods=["POST"])
def proxy_location():
    payload = request.get_json(silent=True) or {}
    try:
        return jsonify(api_client.lookup_location(payload)), 200
    except BackendAPIError as exc:
        return _error_json(exc)


@app.route("/api/hospitals", methods=["GET", "POST"])
def proxy_hospitals():
    payload = request.get_json(silent=True) or {} if request.method == "POST" else request.args.to_dict()
    try:
        return jsonify(api_client.get_hospitals(payload, method=request.method)), 200
    except BackendAPIError as exc:
        return _error_json(exc)


@app.route("/api/history", methods=["GET"])
def proxy_history():
    try:
        return jsonify(api_client.get_history()), 200
    except BackendAPIError as exc:
        return _error_json(exc)


@app.route("/api/scan/<int:scan_id>", methods=["GET"])
def proxy_scan(scan_id: int):
    try:
        return jsonify(api_client.get_scan(scan_id)), 200
    except BackendAPIError as exc:
        return _error_json(exc)


@app.route("/api/stats", methods=["GET"])
def proxy_stats():
    try:
        return jsonify(api_client.get_stats()), 200
    except BackendAPIError as exc:
        return _error_json(exc)


@app.route("/api/report/explanation", methods=["GET"])
def proxy_explanation_pdf():
    return _proxy_pdf("/api/report/explanation", "project_explanation.pdf")


@app.route("/api/report/steps", methods=["GET"])
def proxy_steps_pdf():
    return _proxy_pdf("/api/report/steps", "upload_steps_explained.pdf")


@app.route("/api/report/<int:scan_id>", methods=["GET"])
def proxy_scan_report(scan_id: int):
    return _proxy_pdf(f"/api/report/{scan_id}", f"report_scan_{scan_id}.pdf")


# ── Error Pages ───────────────────────────────────────────────────────────────

@app.errorhandler(404)
def not_found(e):
    return render_template("error.html", code=404, message="Page not found"), 404


@app.errorhandler(413)
def payload_too_large(e):
    msg = f"Uploaded file exceeds maximum allowed size ({MAX_UPLOAD_MB:g} MB)."
    if request.path.startswith("/api/"):
        return jsonify({"status": "error", "error": msg}), 413
    return render_template("error.html", code=413, message=msg), 413


@app.errorhandler(500)
def server_error(e):
    return render_template("error.html", code=500, message="Internal server error"), 500


if __name__ == "__main__":
    logger.info("Starting PancreaAI Frontend UI on http://127.0.0.1:%s (API_BASE_URL=%s)", PORT, API_BASE_URL)
    app.run(host=HOST, port=PORT, debug=FLASK_DEBUG)
