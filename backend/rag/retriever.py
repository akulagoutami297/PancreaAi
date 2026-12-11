"""Retrieve grounded, source-attributed passages relevant to each scan result."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

from .embeddings import DEFAULT_MODEL, embed_texts, get_embedder
from .vector_store import (
    INDEX_DIR as _DEFAULT_INDEX_DIR,
    bm25_scores,
    build_index,
    load_chunks,
    load_manifest,
    resolve_index_dir,
    validate_manifest,
)

logger = logging.getLogger(__name__)

# Exposed at module level so tests and overrides can patch retriever.INDEX_DIR directly
INDEX_DIR = _DEFAULT_INDEX_DIR

DIETARY_QUERY = (
    "diet nutrition eating well digestion weight loss appetite pancreatic enzymes dietitian"
)
DIETARY_CATEGORIES = ("diet", "lifestyle")


def _canonical_url(url: str | None) -> str:
    return str(url or "").strip().rstrip("/").lower()


@lru_cache(maxsize=1)
def _load_faiss_index():
    index_path = Path(INDEX_DIR) / "medical.faiss"
    if not index_path.exists():
        return None
    try:
        import faiss
        return faiss.read_index(str(index_path))
    except Exception as exc:
        logger.info("FAISS index unavailable (%s); using keyword ranking.", exc)
        return None


def _resolve_active_index_dir() -> Path:
    return resolve_index_dir(INDEX_DIR)


def _load_validated_store(index_dir: Path) -> tuple[list[dict], object | None, str]:
    chunks = load_chunks(index_dir)
    if not chunks:
        return [], None, "keyword"

    manifest = load_manifest(index_dir)
    expected_model = os.getenv("RAG_EMBEDDING_MODEL", DEFAULT_MODEL)
    index = _load_faiss_index() if index_dir == _resolve_active_index_dir() else None
    if index is None and (index_dir / "medical.faiss").exists():
        try:
            import faiss
            index = faiss.read_index(str(index_dir / "medical.faiss"))
        except Exception as exc:
            logger.info("FAISS read error (%s); will evaluate keyword fallback.", exc)

    valid, reason = validate_manifest(chunks, manifest, index, expected_model=expected_model)
    if valid and index is not None:
        return chunks, index, "faiss"

    logger.warning("RAG index missing or stale (%s); attempting rebuild from chunks.json.", reason)
    rebuilt = build_index(chunks=chunks, index_dir=index_dir, embedding_model=expected_model)
    _load_faiss_index.cache_clear()
    if rebuilt.get("faiss_built"):
        try:
            import faiss
            reloaded = faiss.read_index(str(index_dir / "medical.faiss"))
            new_manifest = load_manifest(index_dir)
            ok, _ = validate_manifest(chunks, new_manifest, reloaded, expected_model=expected_model)
            if ok:
                return chunks, reloaded, "faiss"
        except Exception as exc:
            logger.warning("Could not reload rebuilt FAISS index: %s", exc)

    logger.warning("Falling back to BM25 keyword retrieval (chunks=%d).", len(chunks))
    return chunks, None, "keyword"


def initialize_retrieval() -> dict:
    """Warm validated chunks and FAISS vector index once at application startup."""
    _load_faiss_index.cache_clear()
    _retrieve_cached.cache_clear()
    _retrieve_dietary_cached.cache_clear()
    active_dir = _resolve_active_index_dir()
    chunks, index, method = _load_validated_store(active_dir)
    if index is not None:
        get_embedder()
    return {
        "documents": len(chunks),
        "faiss": index is not None,
        "method": method,
        "index_dir": str(active_dir),
    }


def ensure_rag_index_ready(auto_ingest: bool | None = None) -> dict:
    """Build rag/index from sources.json when missing, then warm retrieval safely."""
    active_dir = _resolve_active_index_dir()
    chunks_path = active_dir / "chunks.json"
    should_auto_ingest = (
        os.getenv("RAG_AUTO_INGEST_ON_STARTUP", "true").strip().lower() in ("1", "true", "yes")
        if auto_ingest is None
        else bool(auto_ingest)
    )
    if should_auto_ingest and (not chunks_path.exists() or chunks_path.stat().st_size == 0):
        logger.info("RAG index missing at %s; rebuilding from whitelisted sources.json.", active_dir)
        try:
            from .ingest_web import ingest

            ingest(index_dir=active_dir)
        except Exception as exc:
            logger.warning("Automatic RAG index build failed (%s); continuing with available fallback.", exc)
    return initialize_retrieval()


def build_query(case: dict) -> tuple[str, tuple[str, ...]]:
    """Build case-dependent query text and preferred categories from diagnosis & risk."""
    diag = str(case.get("diagnosis") or case.get("prediction") or "").lower()
    risk = str(case.get("risk_level") or "").lower()
    is_positive = bool(case.get("is_tumour")) or "present" in diag or "positive" in diag

    if is_positive or risk in {"high", "critical"}:
        preferred = ("follow_up", "symptoms", "screening")
        extra_risk = "urgent red flag monitoring specialist multidisciplinary referral" if risk in {"high", "critical"} else "specialist follow-up imaging biopsy review"
        query = (
            f"pancreatic tumour finding {diag} {risk} risk jaundice abdominal back pain "
            f"unexplained weight loss {extra_risk} pancreatic cancer follow-up care symptoms"
        ).strip()
        return query, preferred

    preferred = ("risk_factors", "lifestyle", "screening")
    query = (
        f"pancreatic cancer risk factors prevention {diag} {risk} smoking obesity diabetes "
        "chronic pancreatitis family history genetic surveillance screening WHO NIH ACS"
    ).strip()
    return query, preferred


def _query_text(case: dict) -> str:
    return build_query(case)[0]


def _format_chunk_hit(rec: dict, score: float, method: str) -> dict:
    return {
        "chunk_id": rec.get("chunk_id", ""),
        "text": rec.get("text", ""),
        "source_name": rec.get("source_name", rec.get("source", "Medical source")),
        "url": rec.get("url", ""),
        "section": rec.get("section", ""),
        "category": rec.get("category", ""),
        "retrieved_date": rec.get("retrieved_date", ""),
        "score": round(float(score), 4),
        "retrieval_method": method,
        # Backward-compatible aliases kept for callers expecting original fields
        "source": rec.get("source_name", rec.get("source", "Medical source")),
        "path": rec.get("url", ""),
        "excerpt": rec.get("text", ""),
    }


def _select_diverse(
    candidates: list[tuple[float, dict]],
    top_k: int,
    preferred_categories: tuple[str, ...],
    method: str,
    max_per_source: int = 2,
) -> list[dict]:
    """Filter/select up to top_k diverse hits (capped per source_name)."""
    if not candidates:
        return []
    pref_set = set(preferred_categories)
    category_rank = {cat: idx for idx, cat in enumerate(preferred_categories)}

    def sort_key(item: tuple[float, dict]):
        score, rec = item
        cat = rec.get("category", "")
        in_pref = 1 if cat in pref_set else 0
        # Slight tie-break preference for case-relevant categories when scores are close
        return (round(score + (0.04 if in_pref else 0.0), 4), -category_rank.get(cat, 99), score)

    ordered = sorted(candidates, key=sort_key, reverse=True)
    selected: list[dict] = []
    per_source: dict[str, int] = {}
    for score, rec in ordered:
        src = rec.get("source_name") or rec.get("url") or "unknown"
        if per_source.get(src, 0) >= max_per_source:
            continue
        selected.append(_format_chunk_hit(rec, score, method))
        per_source[src] = per_source.get(src, 0) + 1
        if len(selected) >= top_k:
            break
    return selected


def _chunks_signature(index_dir: Path) -> tuple[int, int]:
    chunks_path = index_dir / "chunks.json"
    if not chunks_path.exists():
        return (0, 0)
    st = chunks_path.stat()
    return (int(st.st_mtime_ns), int(st.st_size))


def retrieve_dietary_with_sources(top_k: int | None = None) -> list[dict]:
    """Retrieve top dietary/nutrition chunks restricted to diet/lifestyle categories."""
    effective_top_k = int(top_k if top_k is not None else os.getenv("RAG_DIET_TOP_K", "3"))
    if effective_top_k <= 0:
        return []
    min_score = float(os.getenv("RAG_MIN_SCORE", "0.3"))
    index_dir = _resolve_active_index_dir()
    hits = _retrieve_dietary_cached(
        DIETARY_QUERY,
        effective_top_k,
        min_score,
        str(index_dir),
        _chunks_signature(index_dir),
    )
    return [dict(item) for item in hits]


def retrieve_with_sources(case: dict, top_k: int | None = None) -> list[dict]:
    """Return ranked primary evidence chunks followed by URL-deduplicated dietary chunks."""
    effective_top_k = int(top_k if top_k is not None else os.getenv("RAG_TOP_K", "4"))
    if effective_top_k <= 0:
        return []
    min_score = float(os.getenv("RAG_MIN_SCORE", "0.3"))
    query_text, preferred_categories = build_query(case)
    index_dir = _resolve_active_index_dir()
    index_dir_str = str(index_dir)
    primary_hits = _retrieve_cached(query_text, effective_top_k, min_score, preferred_categories, index_dir_str)
    combined = [dict(item) for item in primary_hits]

    seen_urls = {
        _canonical_url(item.get("url") or item.get("path"))
        for item in combined
        if _canonical_url(item.get("url") or item.get("path"))
    }
    diet_top_k = max(0, int(os.getenv("RAG_DIET_TOP_K", "3")))
    if diet_top_k > 0:
        diet_hits = _retrieve_dietary_cached(
            DIETARY_QUERY,
            diet_top_k,
            min_score,
            index_dir_str,
            _chunks_signature(index_dir),
        )
        appended = 0
        for item in diet_hits:
            url_key = _canonical_url(item.get("url") or item.get("path"))
            if url_key and url_key in seen_urls:
                continue
            if url_key:
                seen_urls.add(url_key)
            combined.append(dict(item))
            appended += 1
            if appended >= diet_top_k:
                break
    return combined


def retrieve(case: dict, top_k: int | None = None) -> list[str]:
    """Plain chunk texts for backwards compatibility."""
    return [item["text"] for item in retrieve_with_sources(case, top_k=top_k)]


@lru_cache(maxsize=128)
def _retrieve_cached(
    query_text: str,
    top_k: int,
    min_score: float,
    preferred_categories: tuple[str, ...],
    index_dir_str: str,
) -> tuple[dict, ...]:
    index_dir = Path(index_dir_str)
    chunks, index, method = _load_validated_store(index_dir)
    if not chunks:
        return ()

    primary_chunks = [c for c in chunks if str(c.get("category") or "").strip().lower() != "diet"]
    if not primary_chunks:
        return ()

    if method == "faiss" and index is not None:
        try:
            query_vec = embed_texts([query_text])
            if query_vec is not None:
                import faiss
                import numpy as np

                q_arr = np.asarray(query_vec, dtype="float32")
                faiss.normalize_L2(q_arr)
                candidate_k = len(chunks)
                scores_arr, indices_arr = index.search(q_arr, candidate_k)
                candidates: list[tuple[float, dict]] = []
                for score_val, idx in zip(scores_arr[0].tolist(), indices_arr[0].tolist()):
                    if (
                        0 <= idx < len(chunks)
                        and float(score_val) >= min_score
                        and str(chunks[idx].get("category") or "").strip().lower() != "diet"
                    ):
                        candidates.append((float(score_val), chunks[idx]))
                selected = _select_diverse(candidates, top_k, preferred_categories, "faiss")
                return tuple(selected)
        except Exception as exc:
            logger.info("FAISS search failed (%s); falling back to keyword BM25.", exc)

    # Keyword BM25 fallback over non-diet corpus so existing ranking/IDF remain unchanged
    scores = bm25_scores(query_text, primary_chunks)
    candidates = [(s, rec) for s, rec in zip(scores, primary_chunks) if s >= min_score and s > 0.0]
    selected = _select_diverse(candidates, top_k, preferred_categories, "keyword")
    return tuple(selected)


@lru_cache(maxsize=32)
def _retrieve_dietary_cached(
    query_text: str,
    top_k: int,
    min_score: float,
    index_dir_str: str,
    chunks_sig: tuple[int, int] = (0, 0),
) -> tuple[dict, ...]:
    del chunks_sig
    index_dir = Path(index_dir_str)
    chunks, index, method = _load_validated_store(index_dir)
    if not chunks or top_k <= 0:
        return ()

    diet_cats = set(DIETARY_CATEGORIES)
    if method == "faiss" and index is not None:
        try:
            query_vec = embed_texts([query_text])
            if query_vec is not None:
                import faiss
                import numpy as np

                q_arr = np.asarray(query_vec, dtype="float32")
                faiss.normalize_L2(q_arr)
                scores_arr, indices_arr = index.search(q_arr, len(chunks))
                candidates: list[tuple[float, dict]] = []
                for score_val, idx in zip(scores_arr[0].tolist(), indices_arr[0].tolist()):
                    if (
                        0 <= idx < len(chunks)
                        and float(score_val) >= min_score
                        and str(chunks[idx].get("category") or "").strip().lower() in diet_cats
                    ):
                        candidates.append((float(score_val), chunks[idx]))
                selected = _select_diverse(
                    candidates,
                    top_k,
                    ("diet", "lifestyle"),
                    "faiss",
                    max_per_source=1,
                )
                return tuple(selected)
        except Exception as exc:
            logger.info("Dietary FAISS search failed (%s); falling back to keyword BM25.", exc)

    scores = bm25_scores(query_text, chunks)
    candidates = [
        (s, rec)
        for s, rec in zip(scores, chunks)
        if s >= min_score and s > 0.0 and str(rec.get("category") or "").strip().lower() in diet_cats
    ]
    selected = _select_diverse(
        candidates,
        top_k,
        ("diet", "lifestyle"),
        "keyword",
        max_per_source=1,
    )
    return tuple(selected)
