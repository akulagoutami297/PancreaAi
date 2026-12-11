"""Orchestrates risk, retrieval, educational guidance, and hospital suggestions."""

import logging
import time
from concurrent.futures import ThreadPoolExecutor

from llm.clinical_assistant import _fallback
from llm.prompts import canonical_url, deduplicate_sources
from llm.report_generator import generate_report_guidance
from rag.retriever import retrieve_with_sources
from recommendation.hospital_finder import find_hospitals, get_hospital_search_status, reverse_geocode
from utils.confidence_engine import interpret_confidence
from utils.explainability import explain_prediction
from utils.risk_engine import DISCLAIMER, assess_risk, configured_thresholds, risk_level

logger = logging.getLogger(__name__)
_HOSPITAL_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="hospital-search")


def _timed_hospital_search(progress_callback=None, **kwargs):
    started = time.perf_counter()
    if progress_callback:
        progress_callback("Hospital Recommendation Retrieval", "started", None)
    hospitals = find_hospitals(**kwargs)
    duration = time.perf_counter() - started
    if progress_callback:
        progress_callback("Hospital Recommendation Retrieval", "completed", round(duration, 4))
    return hospitals, duration


def enrich_result_core(result: dict, location: dict | None = None) -> dict:
    """Attach local risk/explainability data without doing network or model work."""
    started = time.perf_counter()
    timings = dict(result.get("timings") or {})
    location = location or {}
    case = {
        "diagnosis": result.get("prediction", ""),
        "confidence": float(result.get("confidence_pct", result.get("confidence", 0) * 100)),
        "tumour_area": result.get("area_mm2", 0),
        "coverage": result.get("coverage_pct", 0),
    }

    stage_started = time.perf_counter()
    case["risk_level"] = risk_level(case["confidence"], configured_thresholds())
    timings["Clinical Risk Assessment"] = round(time.perf_counter() - stage_started, 4)
    risk_assessment = assess_risk(
        confidence=case["confidence"],
        tumour_area_mm2=case["tumour_area"],
        coverage_pct=case["coverage"],
        features=result.get("features") or {},
        prediction=result.get("prediction"),
        thresholds=configured_thresholds(),
    )
    confidence_interpretation = interpret_confidence(case["confidence"], result.get("prediction", ""))
    explainability = explain_prediction(result)
    guidance = _fallback(case)
    clinical_guidance = {
        "case_summary": guidance["case_summary"],
        "risk_interpretation": guidance["risk_interpretation"],
        "next_steps": guidance["next_steps"],
        "lifestyle_precautions": guidance["lifestyle_precautions"],
        "dietary_suggestions": guidance["dietary_suggestions"],
        "follow_up_recommendations": guidance["follow_up_recommendations"],
        "citations": guidance.get("citations", []),
        "grounding_status": guidance.get("grounding_status", "template-text-no-sources"),
        "disclaimer": guidance["disclaimer"],
        "provider": "offline-safe-fallback",
    }
    location_metadata = {
        "city": location.get("city") or "",
        "state": location.get("state"),
        "country": location.get("country"),
        "latitude": location.get("latitude"),
        "longitude": location.get("longitude"),
    }
    timings["Fast Clinical Enrichment"] = round(time.perf_counter() - started, 4)
    result.update({
        "risk_level": case["risk_level"],
        "ai_summary": guidance["case_summary"],
        "risk_interpretation": guidance["risk_interpretation"],
        "next_steps": guidance["next_steps"],
        "precautions": guidance["lifestyle_precautions"],
        "dietary_suggestions": guidance["dietary_suggestions"],
        "follow_up_recommendations": guidance["follow_up_recommendations"],
        "medical_disclaimer": DISCLAIMER,
        "llm_provider": "pending",
        "recommended_hospitals": [],
        "hospital_search_warning": "Hospital recommendations are loading separately.",
        "hospital_search_status": "pending",
        "hospital_search_radius_km": 0 if location_metadata["latitude"] is not None else None,
        "clinical_enrichment_status": "pending",
        "location_metadata": location_metadata,
        "timings": timings,
        "rag_sources": [],
        "citations": guidance.get("citations", []),
        "retrieved_context": [],
        "clinical_guidance": clinical_guidance,
        "risk_assessment": risk_assessment,
        "confidence_interpretation": confidence_interpretation,
        "explainability": explainability,
    })
    logger.info("PERF stage=Fast Clinical Enrichment duration_s=%.4f", timings["Fast Clinical Enrichment"])
    return result


def enrich_result(result: dict, location: dict | None = None, progress_callback=None) -> dict:
    def report_progress(stage: str, status: str, duration: float | None = None):
        if progress_callback:
            try:
                progress_callback(stage, status, duration)
            except Exception as exc:
                logger.debug("Progress callback failed for %s: %s", stage, exc)

    timings = dict(result.get("timings") or {})
    enrichment_started = time.perf_counter()
    case = {
        "diagnosis": result.get("prediction", ""),
        "confidence": float(result.get("confidence_pct", result.get("confidence", 0) * 100)),
        "tumour_area": result.get("area_mm2", 0),
        "coverage": result.get("coverage_pct", 0),
    }
    report_progress("Clinical Risk Assessment", "started")
    stage_started = time.perf_counter()
    case["risk_level"] = risk_level(case["confidence"], configured_thresholds())
    timings["Clinical Risk Assessment"] = round(time.perf_counter() - stage_started, 4)
    logger.info("PERF stage=Clinical Risk Assessment duration_s=%.4f", timings["Clinical Risk Assessment"])
    report_progress("Clinical Risk Assessment", "completed", timings["Clinical Risk Assessment"])

    location = location or {}
    report_progress("Location Metadata", "started")
    stage_started = time.perf_counter()
    location_metadata = reverse_geocode(
        latitude=location.get("latitude"),
        longitude=location.get("longitude"),
        city=location.get("city"),
        state=location.get("state"),
        country=location.get("country"),
    )
    timings["Location Metadata"] = round(time.perf_counter() - stage_started, 4)
    logger.info("PERF stage=Location Metadata duration_s=%.4f", timings["Location Metadata"])
    report_progress("Location Metadata", "completed", timings["Location Metadata"])

    hospital_future = _HOSPITAL_EXECUTOR.submit(
        _timed_hospital_search,
        progress_callback=report_progress,
        city=location_metadata.get("city", ""),
        speciality=location.get("speciality", "Oncology"),
        latitude=location_metadata.get("latitude"),
        longitude=location_metadata.get("longitude"),
        state=location_metadata.get("state"),
        use_fallback=True,
    )

    report_progress("RAG Retrieval", "started")
    stage_started = time.perf_counter()
    raw_evidence = retrieve_with_sources(case)
    evidence = deduplicate_sources(raw_evidence)
    timings["RAG Retrieval"] = round(time.perf_counter() - stage_started, 4)
    logger.info("PERF stage=RAG Retrieval duration_s=%.4f", timings["RAG Retrieval"])
    report_progress("RAG Retrieval", "completed", timings["RAG Retrieval"])
    context = [item.get("text") or item.get("excerpt", "") for item in evidence]

    report_progress("Gemini Response Generation", "started")
    stage_started = time.perf_counter()
    guidance = generate_report_guidance(case, evidence)
    timings["Gemini Response Generation"] = round(time.perf_counter() - stage_started, 4)
    logger.info("PERF stage=Gemini Response Generation duration_s=%.4f provider=%s",
                timings["Gemini Response Generation"], guidance.get("provider", "unknown"))
    report_progress("Gemini Response Generation", "completed", timings["Gemini Response Generation"])

    # Align rag_sources numbering with cited [n] markers so text, evidence panel, and PDF match 1-to-1
    citations_list = list(guidance.get("citations") or [])
    if citations_list and evidence:
        by_url = {canonical_url(item.get("url")): dict(item) for item in evidence if canonical_url(item.get("url"))}
        aligned: list[dict] = []
        used_urls: set[str] = set()
        for cite in citations_list:
            ukey = canonical_url(cite.get("url"))
            matched = dict(by_url[ukey]) if ukey and ukey in by_url else {
                "source_name": cite.get("source_name", ""),
                "source": cite.get("source_name", ""),
                "url": cite.get("url", ""),
                "path": cite.get("url", ""),
                "section": cite.get("section", ""),
                "retrieved_date": cite.get("retrieved_date", ""),
                "text": "",
                "excerpt": "",
            }
            matched["n"] = cite["n"]
            if cite.get("section") and not matched.get("section"):
                matched["section"] = cite["section"]
            aligned.append(matched)
            if ukey:
                used_urls.add(ukey)
        next_n = len(aligned) + 1
        for item in evidence:
            ukey = canonical_url(item.get("url"))
            if ukey and ukey in used_urls:
                continue
            extra = dict(item)
            extra["n"] = next_n
            next_n += 1
            aligned.append(extra)
        evidence = aligned
        context = [item.get("text") or item.get("excerpt", "") for item in evidence]

    hospitals, hospital_duration = hospital_future.result()
    timings["Hospital Recommendation Retrieval"] = round(hospital_duration, 4)
    logger.info("PERF stage=Hospital Recommendation Retrieval duration_s=%.4f count=%s",
                timings["Hospital Recommendation Retrieval"], len(hospitals))
    has_gps_coordinates = location_metadata.get("latitude") is not None and location_metadata.get("longitude") is not None
    hospital_status = get_hospital_search_status(location_metadata.get("latitude"), location_metadata.get("longitude"))
    hospital_search_warning = (hospitals[0].get("search_warning") if hospitals else None) or hospital_status.get("warning")
    hospital_metrics = {
        "search_time_s": hospital_status.get("hospital_search_time_s", hospital_duration),
        "number_found": hospital_status.get("number_of_hospitals_found", len(hospitals)),
        "number_filtered": hospital_status.get("number_filtered", 0),
        "number_returned": hospital_status.get("number_returned", len(hospitals)),
        "data_source": hospital_status.get("data_source", "OpenStreetMap Overpass"),
    }
    timings["Hospital Search Time"] = round(float(hospital_metrics["search_time_s"] or 0), 4)
    logger.info("PERF hospital metrics: %s", hospital_metrics)
    hospital_search_radius_km = max(
        (int(hospital.get("search_radius_km", 0) or 0) for hospital in hospitals),
        default=int(hospital_status.get("search_radius_km", 500 if has_gps_coordinates else 0) or 0),
    ) or None
    if not hospital_search_warning and not hospitals and has_gps_coordinates:
        hospital_search_warning = "No relevant live hospital results were found within 500 km of the detected GPS location."

    report_progress("Risk and Explainability", "started")
    stage_started = time.perf_counter()
    risk_assessment = assess_risk(
        confidence=case["confidence"],
        tumour_area_mm2=case.get("tumour_area", 0),
        coverage_pct=case.get("coverage", 0),
        features=result.get("features") or {},
        prediction=result.get("prediction"),
        thresholds=configured_thresholds(),
    )
    confidence_interpretation = interpret_confidence(case["confidence"], result.get("prediction", ""))
    explainability = explain_prediction(result)
    timings["Risk and Explainability"] = round(time.perf_counter() - stage_started, 4)
    logger.info("PERF stage=Risk and Explainability duration_s=%.4f", timings["Risk and Explainability"])
    report_progress("Risk and Explainability", "completed", timings["Risk and Explainability"])

    timings["Clinical Enrichment"] = round(time.perf_counter() - enrichment_started, 4)
    logger.info("PERF stage=Clinical Enrichment duration_s=%.4f", timings["Clinical Enrichment"])
    slowest = sorted(timings.items(), key=lambda item: item[1], reverse=True)[:3]
    logger.info("PERF summary clinical_s=%.4f slowest_stages=%s", timings["Clinical Enrichment"], slowest)

    result.update({
        "risk_level": case["risk_level"],
        "ai_summary": guidance.get("case_summary", ""),
        "risk_interpretation": guidance.get("risk_interpretation", ""),
        "next_steps": guidance.get("next_steps", []),
        "precautions": guidance.get("lifestyle_precautions", []),
        "dietary_suggestions": guidance.get("dietary_suggestions", []),
        "follow_up_recommendations": guidance.get("follow_up_recommendations", []),
        "follow_up_guidance": guidance.get("follow_up_recommendations", []),
        "medical_disclaimer": guidance.get("disclaimer", ""),
        "llm_provider": guidance.get("provider", ""),
        "llm_model": guidance.get("model"),
        "llm_fallback_reason": guidance.get("fallback_reason"),
        "recommended_hospitals": hospitals,
        "hospital_search_metrics": hospital_metrics,
        "hospital_search_warning": hospital_search_warning,
        "hospital_search_radius_km": hospital_search_radius_km,
        "location_metadata": location_metadata,
        "timings": timings,
        "retrieved_context": context,
        "rag_sources": evidence,
        "citations": guidance.get("citations", []),
        "clinical_guidance": {
            "case_summary": guidance.get("case_summary", ""),
            "risk_interpretation": guidance.get("risk_interpretation", ""),
            "next_steps": guidance.get("next_steps", []),
            "lifestyle_precautions": guidance.get("lifestyle_precautions", []),
            "dietary_suggestions": guidance.get("dietary_suggestions", []),
            "follow_up_recommendations": guidance.get("follow_up_recommendations", []),
            "citations": guidance.get("citations", []),
            "grounding_status": guidance.get("grounding_status", ""),
            "disclaimer": guidance.get("disclaimer", ""),
            "provider": guidance.get("provider", ""),
            "model": guidance.get("model"),
            "fallback_reason": guidance.get("fallback_reason"),
            "hospital_search_radius_km": hospital_search_radius_km,
        },
        "confidence_interpretation": confidence_interpretation,
        "risk_assessment": risk_assessment,
        "explainability": explainability,
    })

    if hospital_search_warning and result.get("medical_disclaimer"):
        result["medical_disclaimer"] = f"{result['medical_disclaimer']} {hospital_search_warning}"

    return result
