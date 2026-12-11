"""Stable report-facing wrapper for educational guidance."""

from .clinical_assistant import generate_guidance


def generate_report_guidance(case: dict, context: list[dict | str]) -> dict:
    return generate_guidance(case, context)
