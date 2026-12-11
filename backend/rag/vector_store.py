"""Vector store loader, manifest validator, and FAISS/BM25 helpers."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
from pathlib import Path

from .embeddings import DEFAULT_MODEL, embed_texts

logger = logging.getLogger(__name__)

RAG_DIR = Path(__file__).resolve().parent
BACKEND_DIR = RAG_DIR.parent

STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "can", "may", "your", "you", "not", "all", "into", "more", "have", "has",
    "had", "been", "such", "when", "than", "also", "other", "about", "which",
    "while", "should", "could", "would", "only", "very", "most", "some", "these",
    "those", "there", "their", "what", "but", "its", "it", "is", "in", "on",
    "of", "to", "a", "an", "or", "by", "as", "at", "be", "if",
}


def resolve_index_dir(override_dir: Path | str | None = None) -> Path:
    """Resolve an absolute index directory path and ensure it exists."""
    if override_dir:
        candidate = Path(override_dir)
        target = candidate.resolve() if candidate.is_absolute() else (BACKEND_DIR / candidate).resolve()
    else:
        raw = os.getenv("RAG_INDEX_DIR", "").strip()
        if not raw:
            target = (RAG_DIR / "index").resolve()
        else:
            candidate = Path(raw)
            target = candidate.resolve() if candidate.is_absolute() else (BACKEND_DIR / candidate).resolve()
    target.mkdir(parents=True, exist_ok=True)
    return target


INDEX_DIR = resolve_index_dir()


def compute_chunks_hash(chunks: list[dict]) -> str:
    """Deterministic SHA-256 hash over chunks.json list."""
    canonical = json.dumps(chunks, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def load_chunks(index_dir: Path | None = None) -> list[dict]:
    """Load chunk records from rag/index/chunks.json."""
    target_dir = resolve_index_dir(index_dir)
    chunks_path = target_dir / "chunks.json"
    if not chunks_path.exists():
        logger.warning("RAG chunks file missing at %s. Run: python -m rag.ingest_web", chunks_path)
        return []
    try:
        data = json.loads(chunks_path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            logger.warning("Invalid chunks.json format at %s (expected list).", chunks_path)
            return []
        return [item for item in data if isinstance(item, dict) and item.get("text")]
    except Exception as exc:
        logger.warning("Could not read chunks.json at %s: %s", chunks_path, exc)
        return []


def load_manifest(index_dir: Path | None = None) -> dict | None:
    """Load manifest.json describing the FAISS index state."""
    target_dir = resolve_index_dir(index_dir)
    manifest_path = target_dir / "manifest.json"
    if not manifest_path.exists():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception as exc:
        logger.warning("Could not read manifest.json at %s: %s", manifest_path, exc)
        return None


def validate_manifest(
    chunks: list[dict],
    manifest: dict | None,
    index,
    expected_model: str | None = None,
) -> tuple[bool, str]:
    """Check whether chunks.json, manifest.json, and medical.faiss match."""
    if not chunks:
        return False, "chunks.json is empty or missing"
    if not manifest:
        return False, "manifest.json is missing"
    expected_name = expected_model or os.getenv("RAG_EMBEDDING_MODEL", DEFAULT_MODEL)
    if manifest.get("chunk_count") != len(chunks):
        return False, f"chunk_count mismatch (manifest={manifest.get('chunk_count')}, chunks={len(chunks)})"
    actual_hash = compute_chunks_hash(chunks)
    if manifest.get("content_hash") != actual_hash:
        return False, "content_hash mismatch (chunks.json changed)"
    if manifest.get("embedding_model") and manifest.get("embedding_model") != expected_name:
        return False, f"embedding_model mismatch (manifest={manifest.get('embedding_model')}, expected={expected_name})"
    if index is None:
        return False, "FAISS index object is missing"
    if int(getattr(index, "ntotal", -1)) != len(chunks):
        return False, f"FAISS ntotal mismatch (ntotal={getattr(index, 'ntotal', -1)}, chunks={len(chunks)})"
    return True, "ok"


def build_index(chunks: list[dict] | None = None, index_dir: Path | None = None, embedding_model: str | None = None) -> dict:
    """Rebuild FAISS IndexFlatIP + manifest.json from chunks.json (no scraping)."""
    target_dir = resolve_index_dir(index_dir)
    records = chunks if chunks is not None else load_chunks(target_dir)
    if not records:
        return {"backend": "empty", "chunks": 0, "faiss_built": False}

    model_name = embedding_model or os.getenv("RAG_EMBEDDING_MODEL", DEFAULT_MODEL)
    from .ingest_web import build_index_artifacts

    result = build_index_artifacts(records, target_dir, embedding_model=model_name)
    return {
        "backend": "faiss" if result.get("faiss_built") else "keyword",
        "chunks": result.get("chunks", len(records)),
        "faiss_built": bool(result.get("faiss_built")),
        "index_dir": str(target_dir),
    }


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer preserving 2+ char acronyms (e.g. WHO, NIH, CT) minus stopwords."""
    return [tok for tok in re.findall(r"[a-z0-9]{2,}", (text or "").lower()) if tok not in STOPWORDS]


def bm25_scores(query_text: str, chunks: list[dict], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Compute normalized BM25 similarity scores in [0, 1) across chunks."""
    if not chunks:
        return []
    query_tokens = tokenize(query_text)
    if not query_tokens:
        return [0.0] * len(chunks)

    docs_tokens = [
        tokenize(f"{c.get('section', '')} {c.get('source_name', '')} {c.get('category', '')} {c.get('text', '')}")
        for c in chunks
    ]
    n_docs = len(docs_tokens)
    avgdl = sum(len(d) for d in docs_tokens) / max(1, n_docs)

    doc_freq: dict[str, int] = {}
    unique_query = set(query_tokens)
    for term in unique_query:
        doc_freq[term] = sum(1 for doc in docs_tokens if term in doc)

    scores: list[float] = []
    for doc in docs_tokens:
        if not doc:
            scores.append(0.0)
            continue
        tf_counts: dict[str, int] = {}
        for tok in doc:
            tf_counts[tok] = tf_counts.get(tok, 0) + 1
        dl = len(doc)
        raw = 0.0
        matched = 0
        for term in unique_query:
            tf = tf_counts.get(term, 0)
            if tf == 0:
                continue
            matched += 1
            df = doc_freq.get(term, 0)
            idf = math.log(((n_docs - df + 0.5) / (df + 0.5)) + 1.0)
            denom = tf + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
            raw += idf * ((tf * (k1 + 1.0)) / max(1e-9, denom))
        if matched == 0 or raw <= 0.0:
            scores.append(0.0)
        else:
            # Smooth saturation into (0, 1) so min_score thresholds apply consistently
            normalized = raw / (raw + 2.0)
            scores.append(round(normalized, 4))
    return scores
