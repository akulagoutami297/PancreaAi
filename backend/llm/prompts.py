"""Grounded prompts enforcing citation to retrieved official sources only."""

from __future__ import annotations

SYSTEM_PROMPT = (
    "You provide educational information only for an AI-assisted scan review. "
    "Use ONLY the numbered retrieved context [1], [2], ... for all medical statements, "
    "and cite every medical claim inline using [n]. "
    "If the retrieved context does not cover a detail or question, state explicitly: "
    "'not covered by the retrieved sources'. "
    "Do NOT diagnose cancer, do NOT name prescription medications or drug doses, and do NOT give a treatment plan. "
    "Explain uncertainty, recommend review by qualified healthcare professionals, and include this disclaimer verbatim: "
    "This is informational only and is not a medical diagnosis or treatment recommendation. "
    "Consult a qualified healthcare professional."
)


def canonical_url(url: str | None) -> str:
    return str(url or "").strip().rstrip("/").lower()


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


def deduplicate_sources(context: list[dict | str] | str | None) -> list[dict]:
    """Normalize and deduplicate retrieved sources by canonical URL, merging sections."""
    if isinstance(context, str):
        return []

    deduped: list[dict] = []
    by_key: dict[str, int] = {}

    for idx, item in enumerate(context or [], start=1):
        if isinstance(item, dict):
            src = str(item.get("source_name") or item.get("source") or f"Source {idx}").strip()
            url = str(item.get("url") or item.get("path") or "").strip()
            section = str(item.get("section") or "").strip()
            retrieved_date = str(item.get("retrieved_date") or "").strip()
            category = str(item.get("category") or "").strip()
            retrieval_method = str(item.get("retrieval_method") or "").strip()
            raw_score = item.get("score")
            body = str(item.get("text") or item.get("excerpt") or "").strip()
            chunk_id = str(item.get("chunk_id") or "").strip()
        else:
            src = f"Retrieved Context {idx}"
            url = ""
            section = ""
            retrieved_date = ""
            category = ""
            retrieval_method = ""
            raw_score = None
            body = str(item).strip()
            chunk_id = ""
        if not body:
            continue

        key = canonical_url(url) or f"text:{idx}:{src.lower()}"
        if key in by_key:
            existing = deduped[by_key[key]]
            existing["section"] = _merge_sections(existing.get("section", ""), section)
            if body not in existing["text"]:
                existing["text"] = f"{existing['text']}\n\n{body}".strip()
                existing["excerpt"] = existing["text"]
            if raw_score is not None:
                try:
                    existing_score = float(existing["score"]) if existing.get("score") is not None else float("-inf")
                    existing["score"] = round(max(existing_score, float(raw_score)), 4)
                except (TypeError, ValueError):
                    pass
            continue

        entry = {
            "n": len(deduped) + 1,
            "chunk_id": chunk_id,
            "source_name": src,
            "source": src,
            "url": url,
            "path": url,
            "section": section,
            "category": category,
            "retrieved_date": retrieved_date,
            "retrieval_method": retrieval_method,
            "score": round(float(raw_score), 4) if isinstance(raw_score, (int, float)) else raw_score,
            "text": body,
            "excerpt": body,
        }
        by_key[key] = len(deduped)
        deduped.append(entry)

    return deduped


def format_numbered_context(context: list[dict | str] | str) -> tuple[str, list[dict]]:
    """Format retrieved chunks into deduplicated [1], [2], ... blocks and return metadata."""
    if isinstance(context, str):
        text = context.strip()
        return text, []

    normalized = deduplicate_sources(context)
    blocks: list[str] = []
    for meta in normalized:
        header = f"[{meta['n']}] Source: {meta['source_name']}"
        if meta.get("section"):
            header += f" | Section: {meta['section']}"
        if meta.get("url"):
            header += f" | URL: {meta['url']}"
        blocks.append(f"{header}\n{meta['text']}")
    return "\n\n".join(blocks), normalized


def case_prompt(case: dict, context: list[dict | str] | str) -> str:
    formatted_context, _ = format_numbered_context(context)
    context_block = formatted_context if formatted_context else "(No retrieved sources available.)"
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Case metrics (not a diagnosis): {case}\n\n"
        f"Numbered retrieved context:\n{context_block}\n\n"
        "Return a single JSON object with keys:\n"
        "- case_summary (string with inline [n] citations, or state 'not covered by the retrieved sources')\n"
        "- risk_interpretation (string explaining score band uncertainty)\n"
        "- next_steps (list of grounded strings with [n] citations)\n"
        "- lifestyle_precautions (list of grounded strings with [n] citations)\n"
        "- dietary_suggestions (list of 2-4 short, general, educational points based ONLY on the numbered diet/nutrition context chunks, each ending with its [n] citation; do NOT give specific diets, calorie or gram targets, supplements, medicines, enzyme/drug dosages, or claim that food prevents or treats cancer; include one point that individual dietary needs should be discussed with a doctor or registered dietitian; if the context has nothing on diet or nutrition, return an empty list [] and NEVER write 'not covered by the retrieved sources')\n"
        "- follow_up_recommendations (list of grounded strings with [n] citations)\n"
        "- citations (list of objects {\"n\": int, \"source_name\": str, \"url\": str} referencing ONLY supplied [n] indices)\n"
        "- disclaimer (the verbatim disclaimer above)"
    )
