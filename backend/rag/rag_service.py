"""Public RAG service used by clinical enrichment and the evidence panel."""

from __future__ import annotations

from typing import Any

from .retriever import retrieve, retrieve_with_sources


def retrieve_evidence(case: dict, top_k: int | None = None) -> list[dict[str, Any]]:
    """Structured evidence records with source names, URLs, sections, and real scores."""
    return retrieve_with_sources(case, top_k=top_k)


def context_passages(case: dict, top_k: int | None = None) -> list[str]:
    """Plain chunk passages for compatibility callers."""
    return retrieve(case, top_k=top_k)
