"""Format educational recommendations from the interpreter output."""

from __future__ import annotations

from typing import Any

from .clinical_assistant import DISCLAIMER


def build_recommendations(guidance: dict[str, Any]) -> dict[str, Any]:
    """Normalise list fields used by the UI, database, and PDF."""
    def as_list(value: Any) -> list[str]:
        if isinstance(value, list):
            return [str(item) for item in value if str(item).strip()]
        if value:
            return [str(value)]
        return []

    return {
        "case_summary": str(guidance.get("case_summary") or ""),
        "risk_interpretation": str(guidance.get("risk_interpretation") or ""),
        "next_steps": as_list(guidance.get("next_steps")),
        "lifestyle_precautions": as_list(guidance.get("lifestyle_precautions")),
        "dietary_suggestions": as_list(guidance.get("dietary_suggestions")),
        "follow_up_recommendations": as_list(guidance.get("follow_up_recommendations")),
        "specialist_consultation": as_list(guidance.get("specialist_consultation")),
        "disclaimer": str(guidance.get("disclaimer") or DISCLAIMER),
        "provider": str(guidance.get("provider") or "offline-safe-fallback"),
    }
