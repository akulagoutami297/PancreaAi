"""Map raw model confidence into medically cautious suspicion bands."""

from __future__ import annotations

from typing import Any, Mapping

DISCLAIMER = (
    "Educational information only. This is not a medical diagnosis. "
    "Consult a qualified healthcare professional. The system does not prescribe "
    "medication or recommend drug dosages."
)

BANDS = (
    (40.0, "Low Suspicion", "low", "The model score is in a range that often overlaps with normal variation."),
    (70.0, "Indeterminate Finding", "indeterminate", "The score is neither clearly low nor strongly elevated; professional review is required."),
    (85.0, "High Suspicion", "high", "The score is elevated relative to the configured operating point and warrants prompt specialist review."),
    (101.0, "Strong Evidence", "strong", "The score is in the highest configured band. Treat this as a screening signal only, not a diagnosis."),
)


def _percent(confidence: float) -> float:
    value = float(confidence)
    return value * 100.0 if 0.0 <= value <= 1.0 else value


def interpret_confidence(confidence: float, prediction: str | None = None) -> dict[str, Any]:
    """Return status, explanation, and educational recommendation for a 0–100 score."""
    percent = round(_percent(confidence), 1)
    label = "Strong Evidence"
    key = "strong"
    explanation = BANDS[-1][3]
    for upper, name, band_key, text in BANDS:
        if percent < upper:
            label, key, explanation = name, band_key, text
            break

    positive = "Present" in (prediction or "")
    if positive and key == "low":
        recommendation = (
            "A positive label with a low score is internally inconsistent. "
            "Ask a radiologist to review the full series before acting on either output."
        )
    elif key == "low":
        recommendation = (
            "Discuss symptoms, risk factors, and whether further imaging is needed with a clinician. "
            "Do not treat a low screening score as proof that disease is absent."
        )
    elif key == "indeterminate":
        recommendation = (
            "Share the scan, this report, and clinical history with a qualified radiologist or gastroenterologist. "
            "Additional tests may be considered by that clinician."
        )
    elif key == "high":
        recommendation = (
            "Arrange timely review with a pancreatic or oncology specialist. "
            "Bring prior imaging and laboratory results to that appointment."
        )
    else:
        recommendation = (
            "Seek prompt specialist review. This band indicates a strong screening signal only; "
            "treatment decisions belong exclusively to qualified clinicians."
        )

    return {
        "confidence_pct": percent,
        "status": label,
        "band_key": key,
        "explanation": explanation,
        "recommendation": recommendation,
        "disclaimer": DISCLAIMER,
    }


def interpret_from_result(result: Mapping[str, Any]) -> dict[str, Any]:
    confidence = result.get("confidence_pct", result.get("confidence", 0))
    return interpret_confidence(float(confidence or 0), str(result.get("prediction", "")))
