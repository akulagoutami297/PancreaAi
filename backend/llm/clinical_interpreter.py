"""Educational clinical interpreter. Never diagnoses or prescribes."""

from __future__ import annotations

from .clinical_assistant import DISCLAIMER, generate_guidance


def interpret_case(case: dict, context: list[str]) -> dict:
    """Return structured educational interpretation for the results UI and PDF."""
    guidance = generate_guidance(case, context)
    guidance.setdefault("disclaimer", DISCLAIMER)
    guidance.setdefault(
        "specialist_consultation",
        [
            "Ask a radiologist to review the complete acquisition, not only the exported slice.",
            "A gastroenterologist or pancreatic multidisciplinary team should interpret findings alongside history and laboratories.",
            "This tool does not schedule treatment, surgery, chemotherapy, or medication.",
        ],
    )
    return guidance
