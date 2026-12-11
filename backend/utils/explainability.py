"""Human-readable explanations derived from existing pipeline features."""

from __future__ import annotations

from typing import Any, Mapping

DISCLAIMER = (
    "Educational information only. Feature attributions describe model inputs, "
    "not a medical diagnosis. Consult a qualified healthcare professional."
)


def _f(mapping: Mapping[str, Any], *keys: str, default: float = 0.0) -> float:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            try:
                return float(mapping[key])
            except (TypeError, ValueError):
                continue
    return default


def explain_prediction(result: Mapping[str, Any]) -> dict[str, Any]:
    """Build why-the-model-predicted-this notes from lesion and ROI features."""
    features = result.get("features") or {}
    bright = _f(features, "bright_pct")
    contrast = _f(features, "contrast")
    hetero = _f(features, "roi_std")
    coverage = _f(result, "coverage_pct")
    area = _f(result, "area_mm2")
    prediction = str(result.get("prediction", "Unknown"))
    positive = "Present" in prediction

    notes: list[str] = []
    if bright >= 0.05:
        notes.append(
            f"Bright-pixel concentration inside the ROI is {bright * 100:.1f}%, "
            "which the feature engine treats as a focal hyperdense cue."
        )
    elif bright >= 0.02:
        notes.append(
            f"Modest bright-pixel concentration ({bright * 100:.1f}%) contributed a weak focal cue."
        )
    else:
        notes.append(
            f"Bright-pixel concentration is low ({bright * 100:.1f}%), so focal density was not a dominant cue."
        )

    if contrast >= 1.4:
        notes.append(
            f"Lesion-to-background contrast is {contrast:.2f}, indicating a relatively distinct local intensity difference."
        )
    else:
        notes.append(
            f"Lesion-to-background contrast is {contrast:.2f}, so intensity difference alone is limited."
        )

    if hetero >= 0.18:
        notes.append(
            f"ROI intensity heterogeneity (std {hetero:.3f}) is elevated, which can reflect mixed tissue appearance on CT."
        )
    else:
        notes.append(
            f"ROI intensity heterogeneity is modest (std {hetero:.3f})."
        )

    if result.get("segmentation_available") is False:
        notes.append(
            "Area and coverage were not computed because a reliable segmentation mask was not available."
        )
    elif coverage >= 3.0:
        notes.append(
            f"Segmented coverage of the ROI is {coverage:.2f}% (~{area:.1f} mm²), a non-trivial localised region."
        )
    else:
        notes.append(
            f"Segmented coverage is {coverage:.2f}% (~{area:.1f} mm²). Small regions can be noise or true focal findings."
        )

    summary = (
        f"The pipeline labelled this scan “{prediction}”. "
        "The notes below describe imaging features used by the screening models; they are not a radiologist report."
        if positive
        else f"The pipeline labelled this scan “{prediction}”. Feature magnitudes were generally modest."
    )

    return {
        "headline": "Why did the model predict this?",
        "summary": summary,
        "notes": notes,
        "drivers": {
            "bright_pixel_concentration": round(bright, 4),
            "lesion_contrast": round(contrast, 4),
            "heterogeneity": round(hetero, 4),
            "roi_coverage_pct": round(coverage, 2),
            "estimated_area_mm2": round(area, 2),
        },
        "disclaimer": DISCLAIMER,
    }
