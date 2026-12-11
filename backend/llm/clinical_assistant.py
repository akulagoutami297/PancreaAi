"""LLM adapter with source-grounded prompting, citation validation, and safe fallback."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

from .prompts import SYSTEM_PROMPT, canonical_url, case_prompt, format_numbered_context

logger = logging.getLogger(__name__)

_BACKEND_DIR = Path(__file__).resolve().parent.parent
try:
    from dotenv import load_dotenv

    load_dotenv(_BACKEND_DIR / ".env", override=False)
except ImportError:
    pass

DISCLAIMER = (
    "This is informational only and is not a medical diagnosis or treatment recommendation. "
    "Consult a qualified healthcare professional."
)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_TIMEOUT_MS = 30000
FALLBACK_GEMINI_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
)
REQUIRED_GUIDANCE_TEXT_FIELDS = ("case_summary", "risk_interpretation")
REQUIRED_GUIDANCE_LIST_FIELDS = (
    "next_steps",
    "lifestyle_precautions",
    "follow_up_recommendations",
)
DIETARY_SAFE_FALLBACK = (
    "General nutrition needs vary with each person's health; ask your doctor or a registered dietitian for personalised advice."
)

_LLM_STATUS_LOCK = threading.Lock()
_LLM_STATUS: dict[str, Any] = {
    "last_status": "not_called",
    "active_model": None,
    "reason": None,
}


def _sanitize_error_text(text: Any, api_key: str = "") -> str:
    msg = re.sub(r"\s+", " ", str(text or "")).strip()
    if api_key:
        msg = msg.replace(api_key, "[REDACTED]")
    msg = re.sub(r"([?&]key=)[^&\s\"']+", r"\1[REDACTED]", msg, flags=re.IGNORECASE)
    msg = re.sub(r"AIza[0-9A-Za-z\-_]{20,}", "[REDACTED]", msg)
    if len(msg) > 220:
        msg = msg[:217].rstrip() + "..."
    return msg


def _record_llm_status(last_status: str, active_model: str | None = None, reason: str | None = None) -> None:
    with _LLM_STATUS_LOCK:
        _LLM_STATUS["last_status"] = last_status
        _LLM_STATUS["active_model"] = active_model
        _LLM_STATUS["reason"] = reason


def get_llm_status() -> dict[str, Any]:
    """Return current LLM configuration and most recent runtime status without secrets."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    configured_model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    with _LLM_STATUS_LOCK:
        state = dict(_LLM_STATUS)
    if not api_key and state["last_status"] == "not_called":
        reason = "GEMINI_API_KEY is not set"
    else:
        reason = state["reason"]
    return {
        "configured": bool(api_key),
        "model": configured_model,
        "active_model": state["active_model"],
        "last_status": state["last_status"],
        "reason": reason,
    }


def _merge_sections(existing: str, incoming: str) -> str:
    parts: list[str] = []
    seen: set[str] = set()
    for raw in (existing, incoming):
        for piece in str(raw or "").split(";"):
            clean = piece.strip()
            key = clean.lower()
            if clean and key not in seen:
                seen.add(key)
                parts.append(clean)
    return "; ".join(parts)


def _deduplicate_and_renumber_citations(citations: list[dict]) -> tuple[list[dict], dict[int, int]]:
    deduped: list[dict] = []
    by_key: dict[str, int] = {}
    num_map: dict[int, int] = {}

    for entry in citations:
        orig_num = int(entry["n"])
        url_key = canonical_url(entry.get("url"))
        src_name = str(entry.get("source_name") or f"Source {orig_num}").strip()
        key = url_key or f"name:{src_name.lower()}"
        if key in by_key:
            target_idx = by_key[key]
            existing = deduped[target_idx]
            existing["section"] = _merge_sections(existing.get("section", ""), entry.get("section", ""))
            num_map[orig_num] = existing["n"]
            continue

        new_num = len(deduped) + 1
        by_key[key] = len(deduped)
        num_map[orig_num] = new_num
        cleaned = dict(entry)
        cleaned["n"] = new_num
        deduped.append(cleaned)

    return deduped, num_map


def validate_citations(raw_citations: Any, supplied_chunks: list[dict]) -> list[dict]:
    """Keep only citations whose [n] exists in the supplied context chunks."""
    by_num = {chunk["n"]: chunk for chunk in supplied_chunks}
    seen: set[int] = set()
    valid: list[dict] = []
    if not isinstance(raw_citations, list):
        return valid

    for entry in raw_citations:
        if not isinstance(entry, dict):
            continue
        try:
            num = int(entry.get("n"))
        except (TypeError, ValueError):
            continue
        if num not in by_num or num in seen:
            continue
        seen.add(num)
        authoritative = by_num[num]
        valid.append({
            "n": num,
            "source_name": authoritative["source_name"],
            "url": authoritative["url"],
            "section": authoritative.get("section", ""),
            "retrieved_date": authoritative.get("retrieved_date", ""),
        })
    return valid


def _rewrite_inline_citations(value: Any, num_map: dict[int, int]) -> Any:
    pattern = re.compile(r"\[(\d+)\]")

    def clean_str(text: str) -> str:
        def _sub(match: re.Match) -> str:
            num = int(match.group(1))
            mapped = num_map.get(num)
            return f"[{mapped}]" if mapped is not None else ""

        cleaned = pattern.sub(_sub, text)
        return re.sub(r"\s{2,}", " ", cleaned).replace(" .", ".").replace(" ,", ",").strip()

    if isinstance(value, str):
        return clean_str(value)
    if isinstance(value, list):
        return [clean_str(str(item)) for item in value if clean_str(str(item))]
    return value


def _fallback(case: dict, context: list[dict | str] | None = None, reason: str | None = None) -> dict:
    _, supplied = format_numbered_context(context or [])
    diagnosis = case.get("diagnosis", "an indeterminate finding")
    confidence = float(case.get("confidence", 0) or 0)
    risk = case.get("risk_level", "Low")
    positive = "Present" in str(diagnosis)

    if not supplied:
        out = {
            "case_summary": (
                f"[Template text, no sources used] The screening pipeline reported {diagnosis} "
                f"with {confidence:.1f}% model confidence. This summary is template text, no sources used, "
                "and requires review by a qualified healthcare professional."
            ),
            "risk_interpretation": (
                f"The configured confidence band is {risk} (template text, no sources used). "
                "Model confidence is not the same as clinical risk and should not be interpreted as a diagnosis."
            ),
            "next_steps": [
                "Template text, no sources used: discuss the complete scan and report with a qualified radiologist or clinician.",
                "Provide relevant clinical history, symptoms, prior scans, and laboratory results for professional review.",
            ],
            "lifestyle_precautions": [
                "Template text, no sources used: ask a qualified clinician before changing activity, diet, or lifestyle.",
            ],
            "dietary_suggestions": [
                DIETARY_SAFE_FALLBACK,
            ],
            "follow_up_recommendations": [
                "Template text, no sources used: arrange timely professional follow-up to interpret the imaging findings."
                if positive else
                "Template text, no sources used: follow clinician guidance for routine follow-up and seek care if symptoms develop.",
            ],
            "citations": [],
            "grounding_status": "template-text-no-sources",
            "disclaimer": DISCLAIMER,
            "provider": "offline-safe-fallback",
        }
        if reason:
            out["fallback_reason"] = reason
        return out

    diet_candidates = [
        item for item in supplied if str(item.get("category") or "").strip().lower() in {"diet", "lifestyle"}
    ]
    selected_supplied: list[dict] = list(supplied[:4])
    seen_supplied_urls = {canonical_url(item.get("url")) for item in selected_supplied if canonical_url(item.get("url"))}
    for item in diet_candidates:
        ukey = canonical_url(item.get("url"))
        if ukey and ukey in seen_supplied_urls:
            continue
        if ukey:
            seen_supplied_urls.add(ukey)
        selected_supplied.append(item)

    raw_citations = [
        {
            "n": item["n"],
            "source_name": item["source_name"],
            "url": item["url"],
            "section": item.get("section", ""),
            "retrieved_date": item.get("retrieved_date", ""),
            "category": item.get("category", ""),
        }
        for item in selected_supplied
    ]
    citations, _ = _deduplicate_and_renumber_citations(raw_citations)
    cite_tags = " ".join(f"[{c['n']}]" for c in citations[:2])
    diet_cite = next(
        (c for c in citations if str(c.get("category") or "").strip().lower() in {"diet", "lifestyle"}),
        None,
    )
    for c in citations:
        c.pop("category", None)
    dietary_lines = (
        [f"Ask a qualified clinician or registered dietitian for personalised nutritional advice [{diet_cite['n']}]."]
        if diet_cite is not None else
        [DIETARY_SAFE_FALLBACK]
    )

    out = {
        "case_summary": (
            f"The screening pipeline reported {diagnosis} with {confidence:.1f}% model confidence. "
            f"Consult a qualified healthcare professional to review these findings alongside educational background sources {cite_tags}."
        ),
        "risk_interpretation": (
            f"The configured confidence band is {risk}. Model confidence reflects imaging score thresholds, "
            "not a clinical diagnosis, and requires qualified medical evaluation."
        ),
        "next_steps": [
            "Discuss the complete scan and report with a qualified radiologist or clinician.",
            f"Review relevant educational references listed in References {cite_tags} with your care team.",
        ],
        "lifestyle_precautions": [
            "Ask a qualified clinician before making changes to physical activity, lifestyle, or ongoing care.",
            "Avoid tobacco use and limit alcohol intake where medically appropriate.",
        ],
        "dietary_suggestions": dietary_lines,
        "follow_up_recommendations": [
            "Arrange timely professional follow-up to interpret imaging findings and any abdominal or systemic symptoms."
            if positive else
            "Follow clinician guidance for routine follow-up and seek prompt care if new symptoms develop.",
        ],
        "citations": citations,
        "grounding_status": "grounded-fallback",
        "disclaimer": DISCLAIMER,
        "provider": "offline-safe-fallback",
    }
    if reason:
        out["fallback_reason"] = reason
    return out


def _strip_json_code_fences(raw_text: str) -> str:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _parse_and_validate_gemini_json(raw_text: str) -> dict:
    cleaned = _strip_json_code_fences(raw_text)
    if not cleaned:
        raise ValueError("Gemini returned an empty response.")
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Gemini JSON response must be an object.")

    missing: list[str] = []
    for key in REQUIRED_GUIDANCE_TEXT_FIELDS:
        val = parsed.get(key)
        if not isinstance(val, str) or not val.strip():
            missing.append(key)

    for key in REQUIRED_GUIDANCE_LIST_FIELDS:
        val = parsed.get(key)
        if not isinstance(val, list) or not any(isinstance(item, str) and item.strip() for item in val):
            missing.append(key)

    diet_val = parsed.get("dietary_suggestions")
    if not isinstance(diet_val, list):
        missing.append("dietary_suggestions")

    if "citations" not in parsed or not isinstance(parsed.get("citations"), list):
        missing.append("citations")

    if missing:
        raise ValueError(f"Gemini JSON missing or invalid fields: {', '.join(missing)}")

    return parsed


def _is_model_unavailable_error(exc: Exception) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(
        marker in text
        for marker in (
            "404",
            "not_found",
            "not found",
            "is no longer available",
            "unsupported",
            "invalid model",
        )
    )


def _candidate_models(configured_model: str) -> list[str]:
    ordered: list[str] = []
    for candidate in (configured_model, *FALLBACK_GEMINI_MODELS):
        clean = (candidate or "").strip()
        if clean and clean not in ordered:
            ordered.append(clean)
    return ordered


def _configured_timeout_ms() -> int:
    raw = os.getenv("GEMINI_TIMEOUT_MS", str(DEFAULT_GEMINI_TIMEOUT_MS)).strip()
    try:
        return max(1000, int(raw or DEFAULT_GEMINI_TIMEOUT_MS))
    except ValueError:
        return DEFAULT_GEMINI_TIMEOUT_MS


@lru_cache(maxsize=4)
def _get_gemini_client(api_key: str, timeout_ms: int = DEFAULT_GEMINI_TIMEOUT_MS):
    from google import genai
    from google.genai import types

    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=timeout_ms))


def _normalize_multi_citations(text: str) -> str:
    """Split multi-number citation brackets like '[3, 4]' into '[3] [4]'."""
    return re.sub(
        r"\[(\d+(?:\s*,\s*\d+)+)\]",
        lambda m: " ".join(f"[{part.strip()}]" for part in m.group(1).split(",")),
        text,
    )


def _validate_dietary_suggestions(raw_items: Any, num_map: dict[int, int]) -> list[str]:
    """Validate dietary items: require cited [n] markers to exist, drop 'not covered', or use safe fallback."""
    if not isinstance(raw_items, list):
        return [DIETARY_SAFE_FALLBACK]

    cleaned: list[str] = []
    cite_pattern = re.compile(r"\[(\d+)\]")
    for entry in raw_items:
        text = re.sub(r"\s+", " ", str(entry or "")).strip()
        if not text:
            continue
        if "not covered by the retrieved sources" in text.lower() or "not covered" in text.lower():
            continue
        text = _normalize_multi_citations(text)
        cited_nums = [int(m) for m in cite_pattern.findall(text)]
        if cited_nums and any(n not in num_map for n in cited_nums):
            continue
        rewritten = _rewrite_inline_citations(text, num_map)
        if rewritten and "not covered" not in rewritten.lower():
            cleaned.append(rewritten)

    return cleaned or [DIETARY_SAFE_FALLBACK]


def _sanitize_gemini_output(raw: dict, supplied_chunks: list[dict]) -> dict:
    valid_citations = validate_citations(raw.get("citations"), supplied_chunks)
    deduped_citations, num_map = _deduplicate_and_renumber_citations(valid_citations)

    result = dict(raw)
    for key in (
        "case_summary",
        "risk_interpretation",
        "next_steps",
        "lifestyle_precautions",
        "follow_up_recommendations",
    ):
        if key in result:
            result[key] = _rewrite_inline_citations(result[key], num_map)
    result["dietary_suggestions"] = _validate_dietary_suggestions(result.get("dietary_suggestions"), num_map)
    result["citations"] = deduped_citations
    result["disclaimer"] = DISCLAIMER
    result["provider"] = "gemini"
    result["grounding_status"] = "grounded-gemini" if deduped_citations else "gemini-no-valid-citations"
    return result


def _call_gemini_validated(client, model_name: str, prompt_text: str) -> dict:
    from google.genai import types

    last_validation_error: Exception | None = None
    for attempt in range(2):
        response = client.models.generate_content(
            model=model_name,
            contents=prompt_text,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )
        raw_text = getattr(response, "text", None) or ""
        try:
            validated = _parse_and_validate_gemini_json(raw_text)
            validated["disclaimer"] = DISCLAIMER
            validated["provider"] = "gemini"
            validated["model"] = model_name
            return validated
        except (json.JSONDecodeError, ValueError) as exc:
            last_validation_error = exc
            logger.warning(
                "Gemini output validation failed for model=%s on attempt %d/2 (%s: %s).",
                model_name,
                attempt + 1,
                type(exc).__name__,
                _sanitize_error_text(exc),
            )
    assert last_validation_error is not None
    raise last_validation_error


@lru_cache(maxsize=64)
def _generate_guidance_cached(
    payload: str,
    model: str,
    api_key_hash: str = "",
    timeout_ms: int = DEFAULT_GEMINI_TIMEOUT_MS,
) -> dict:
    del api_key_hash
    request_data = json.loads(payload)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    try:
        client = _get_gemini_client(api_key, timeout_ms)
    except TypeError:
        # Backwards-compatible fallback for tests patching _get_gemini_client with 1 arg
        client = _get_gemini_client(api_key)

    prompt_text = case_prompt(request_data["case"], request_data["context"])
    candidates = _candidate_models(model)
    last_error: Exception | None = None

    for idx, candidate_model in enumerate(candidates):
        try:
            result = _call_gemini_validated(client, candidate_model, prompt_text)
            if idx > 0:
                logger.warning(
                    "Configured GEMINI_MODEL=%s was unavailable; succeeded using fallback model=%s.",
                    model,
                    candidate_model,
                )
            return result
        except Exception as exc:
            last_error = exc
            if _is_model_unavailable_error(exc) and idx + 1 < len(candidates):
                logger.warning(
                    "Gemini model %s unavailable (%s); trying next fallback model.",
                    candidate_model,
                    _sanitize_error_text(exc, api_key),
                )
                continue
            raise

    assert last_error is not None
    raise last_error


def generate_guidance(case: dict, context: list[dict | str]) -> dict:
    _, supplied = format_numbered_context(context)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        reason = "GEMINI_API_KEY is not set"
        _record_llm_status("fallback", active_model=None, reason=reason)
        return _fallback(case, context, reason=reason)

    model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    timeout_ms = _configured_timeout_ms()
    api_key_hash = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12]

    try:
        payload = json.dumps({"case": case, "context": supplied or context}, sort_keys=True, separators=(",", ":"))
        result = dict(_generate_guidance_cached(payload, model, api_key_hash, timeout_ms))
        sanitized = _sanitize_gemini_output(result, supplied)
        used_model = sanitized.get("model") or model
        _record_llm_status("ok", active_model=used_model, reason=None)
        return sanitized
    except Exception as exc:
        reason = f"{type(exc).__name__}: {_sanitize_error_text(exc, api_key)}"
        logger.exception("Gemini generate_guidance failed (%s: %s); falling back.", type(exc).__name__, _sanitize_error_text(exc, api_key))
        _record_llm_status("fallback", active_model=model, reason=reason)
        return _fallback(case, context, reason=reason)
