"""Configurable, explainable risk categorisation for educational decision support."""

from __future__ import annotations

import os
from typing import Any, Mapping

DEFAULT_THRESHOLDS = {"medium": 40.0, "high": 70.0, "critical": 85.0}

DISCLAIMER = (
    "Educational information only. Risk bands are screening heuristics, not a medical "
    "diagnosis or staging system. Consult a qualified healthcare professional. "
    "No treatment or medication is recommended by this system."
)


def risk_level(confidence: float, thresholds: Mapping[str, float] | None = None) -> str:
    """Return Low/Medium/High/Critical from a 0..1 or 0..100 confidence value."""
    value = float(confidence)
    percent = value * 100 if 0 <= value <= 1 else value
    limits = dict(DEFAULT_THRESHOLDS)
    limits.update(thresholds or {})
    if percent > limits["critical"]:
        return "Critical"
    if percent >= limits["high"]:
        return "High"
    if percent >= limits["medium"]:
        return "Medium"
    return "Low"


def configured_thresholds() -> dict[str, float]:
    """Read optional percentage thresholds from environment variables."""
    return {
        key: float(os.getenv(f"RISK_{key.upper()}_PERCENT", value))
        for key, value in DEFAULT_THRESHOLDS.items()
    }


def _to_percent(confidence: float) -> float:
    value = float(confidence)
    return value * 100.0 if 0.0 <= value <= 1.0 else value


def assess_risk(
    confidence: float,
    tumour_area_mm2: float = 0.0,
    coverage_pct: float = 0.0,
    features: Mapping[str, Any] | None = None,
    prediction: str | None = None,
    thresholds: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Combine confidence, morphology, and lesion features into a risk band.

    Existing ``risk_level(confidence)`` remains the backward-compatible helper.
    """
    percent = _to_percent(confidence)
    features = features or {}
    contrast = float(features.get("contrast") or 0.0)
    bright = float(features.get("bright_pct") or 0.0)
    hetero = float(features.get("roi_std") or 0.0)
    positive = "Present" in (prediction or "")

    score = percent
    drivers: list[str] = [f"Model confidence contributes {percent:.1f} points."]
    if tumour_area_mm2 >= 40:
        score += 8
        drivers.append(f"Estimated lesion area {tumour_area_mm2:.1f} mm² increased the composite score.")
    elif tumour_area_mm2 >= 15:
        score += 4
        drivers.append(f"Estimated lesion area {tumour_area_mm2:.1f} mm² added a modest increment.")
    if coverage_pct >= 4:
        score += 6
        drivers.append(f"ROI coverage {coverage_pct:.2f}% increased the composite score.")
    elif coverage_pct >= 1.5:
        score += 3
        drivers.append(f"ROI coverage {coverage_pct:.2f}% added a modest increment.")
    if contrast >= 1.8:
        score += 4
        drivers.append(f"Lesion contrast {contrast:.2f} supported a higher band.")
    if bright >= 0.06:
        score += 3
        drivers.append(f"Bright-pixel concentration {bright * 100:.1f}% supported a higher band.")
    if hetero >= 0.22:
        score += 3
        drivers.append(f"Intensity heterogeneity {hetero:.3f} supported a higher band.")

    if not positive:
        score = min(score, float((thresholds or configured_thresholds()).get("high", 70.0)) - 0.1)
        drivers.append("Negative screening label caps the educational risk band below High.")

    level = risk_level(score, thresholds or configured_thresholds())
    explanations = {
        "Low": "Composite cues are limited. Residual clinical risk can still exist and needs professional judgement.",
        "Medium": "Mixed imaging cues place this case in an indeterminate educational band. Specialist review is appropriate.",
        "High": "Multiple screening cues are elevated. This is not a diagnosis; prompt clinical review is strongly advised.",
        "Critical": "The composite screening score is in the highest band. Urgent professional assessment is advised. This is not a diagnosis.",
    }
    return {
        "risk_level": level,
        "composite_score": round(min(score, 100.0), 1),
        "confidence_pct": round(percent, 1),
        "explanation": explanations[level],
        "drivers": drivers,
        "inputs": {
            "tumour_area_mm2": tumour_area_mm2,
            "coverage_pct": coverage_pct,
            "contrast": contrast,
            "bright_pct": bright,
            "roi_std": hetero,
        },
        "disclaimer": DISCLAIMER,
    }
