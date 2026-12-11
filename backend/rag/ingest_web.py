"""Web ingestion pipeline for verified pancreatic cancer educational sources.

Run from backend/:
    python -m rag.ingest_web
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse

import requests

try:
    from bs4 import BeautifulSoup
except ImportError:  # pragma: no cover - optional only until installed
    BeautifulSoup = None

from .embeddings import DEFAULT_MODEL, embed_texts

logger = logging.getLogger(__name__)

RAG_DIR = Path(__file__).resolve().parent
BACKEND_DIR = RAG_DIR.parent
DEFAULT_SOURCES_FILE = RAG_DIR / "sources.json"
USER_AGENT = "PancreaAI-MedicalRAG/1.0 (+educational-clinical-support)"
ALLOWED_CATEGORIES = {"symptoms", "risk_factors", "screening", "follow_up", "lifestyle", "diet"}


def _resolve_backend_path(env_key: str, default_path: Path) -> Path:
    raw = os.getenv(env_key, "").strip()
    if not raw:
        return default_path.resolve()
    candidate = Path(raw)
    return candidate.resolve() if candidate.is_absolute() else (BACKEND_DIR / candidate).resolve()


def default_sources_file() -> Path:
    return _resolve_backend_path("RAG_SOURCES_FILE", DEFAULT_SOURCES_FILE)


def default_index_dir() -> Path:
    path = _resolve_backend_path("RAG_INDEX_DIR", RAG_DIR / "index")
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_sources(sources_path: Path | None = None) -> list[dict]:
    """Load the official source whitelist from sources.json."""
    target = Path(sources_path) if sources_path else default_sources_file()
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {target}")
    return data


def _normalize_host(url: str) -> str:
    parsed = urlparse(url)
    return (parsed.hostname or "").lower()


def build_domain_allowlist(sources: Iterable[dict]) -> set[str]:
    """Derive exact allowed hostnames from verified sources in sources.json."""
    hosts: set[str] = set()
    for item in sources:
        url = str(item.get("url") or "").strip()
        host = _normalize_host(url)
        if host:
            hosts.add(host)
    return hosts


def validate_url(url: str, allowed_domains: set[str]) -> str:
    """Ensure URL uses HTTPS and belongs strictly to the whitelisted domains."""
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not host:
        raise ValueError(f"Invalid or non-HTTPS URL rejected: {url}")
    if host not in allowed_domains:
        raise ValueError(f"Domain '{host}' is not in the whitelisted sources.json domains.")
    return parsed.geturl()


def fetch_url(url: str, allowed_domains: set[str], timeout: float = 15.0) -> tuple[str, str]:
    """Fetch a single whitelisted URL safely with domain re-validation after redirects."""
    checked_url = validate_url(url, allowed_domains)
    resp = requests.get(
        checked_url,
        headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"},
        timeout=timeout,
        allow_redirects=True,
    )
    resp.raise_for_status()
    final_url = validate_url(resp.url or checked_url, allowed_domains)
    return resp.text, final_url


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return cleaned[:40] or "source"


def _strip_boilerplate(soup) -> object:
    for tag in soup.find_all(["script", "style", "noscript", "svg", "nav", "header", "footer", "aside", "form", "iframe", "button"]):
        tag.decompose()
    noise_pattern = re.compile(
        r"\b(breadcrumb|breadcrumbs|cookie|cookies|banner|sidebar|site-nav|navbar|footer|social-share|share|newsletter|feedback|site-search|helpline)\b",
        re.I,
    )
    for tag in list(soup.find_all(True)):
        if getattr(tag, "attrs", None) is None:
            continue
        # Never strip containers holding primary article structure or H1 headings
        if tag.find(["main", "article", "h1"]) is not None:
            continue
        role = str(tag.attrs.get("role") or "").lower()
        classes = " ".join(tag.attrs.get("class") or []) if isinstance(tag.attrs.get("class"), list) else str(tag.attrs.get("class") or "")
        el_id = str(tag.attrs.get("id") or "")
        if role in {"navigation", "banner", "contentinfo", "complementary"} or noise_pattern.search(f"{classes} {el_id}"):
            tag.decompose()
    return (
        soup.find("main")
        or soup.find("article")
        or soup.find(id="center-right-container")
        or soup.find(attrs={"role": "main"})
        or soup.body
        or soup
    )


def _split_words_with_overlap(words: list[str], min_words: int, max_words: int, overlap_words: int) -> list[list[str]]:
    if not words:
        return []
    if len(words) <= max_words:
        return [words]

    chunks: list[list[str]] = []
    start = 0
    step = max(1, max_words - overlap_words)
    while start < len(words):
        end = min(len(words), start + max_words)
        piece = words[start:end]
        if len(piece) < min_words and chunks and len(chunks[-1]) + len(piece) <= max_words + 40:
            chunks[-1].extend(words[start + overlap_words:] if len(piece) > overlap_words else piece)
            break
        chunks.append(piece)
        if end >= len(words):
            break
        start += step
    return chunks


def clean_and_chunk_html(
    html: str,
    source_name: str,
    url: str,
    category: str,
    retrieved_date: str | None = None,
    min_words: int = 150,
    max_words: int = 300,
    overlap_words: int = 35,
) -> list[dict]:
    """Clean HTML boilerplate, split by headings, and build 150-300 word overlapping chunks."""
    if BeautifulSoup is None:
        raise ImportError("beautifulsoup4 is required for HTML ingestion.")

    date_str = retrieved_date or datetime.now(timezone.utc).date().isoformat()
    parser = "lxml"
    try:
        import lxml  # noqa: F401
    except ImportError:
        parser = "html.parser"
    soup = BeautifulSoup(html, parser)
    root_el = _strip_boilerplate(soup)

    sections: list[tuple[str, list[str]]] = []
    current_section = source_name
    current_blocks: list[str] = []

    for node in root_el.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        # Avoid double-counting <li> text when nested <p> exists inside it or nested heading children
        if node.name in {"p", "li"} and node.find_parent(["li", "p"]) is not None and node.name == "p":
            continue
        text = re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip()
        if not text:
            continue
        if node.name in {"h1", "h2", "h3", "h4"}:
            if current_blocks:
                sections.append((current_section, current_blocks))
                current_blocks = []
            current_section = text
        else:
            if len(text.split()) >= 4:
                current_blocks.append(text)

    if current_blocks:
        sections.append((current_section, current_blocks))

    # Fallback if a page used plain divs instead of <p>/<li>
    if not sections:
        plain = re.sub(r"\s+", " ", root_el.get_text(" ", strip=True)).strip()
        if plain:
            sections.append((source_name, [plain]))

    # Merge overly short adjacent sections (< min_words) with their neighbor before chunking
    merged_sections: list[tuple[str, list[str]]] = []
    for sec_title, blocks in sections:
        sec_words = sum(len(b.split()) for b in blocks)
        if merged_sections:
            prev_title, prev_blocks = merged_sections[-1]
            prev_words = sum(len(b.split()) for b in prev_blocks)
            if (prev_words < min_words or sec_words < 60) and prev_words + sec_words <= max_words:
                merged_title = prev_title if prev_words >= sec_words else sec_title
                merged_sections[-1] = (merged_title, prev_blocks + blocks)
                continue
        merged_sections.append((sec_title, blocks))

    chunks: list[dict] = []
    slug = _slugify(source_name)
    counter = 1
    for sec_title, blocks in merged_sections:
        words = " ".join(blocks).split()
        if len(words) < 25:
            continue
        for piece in _split_words_with_overlap(words, min_words=min_words, max_words=max_words, overlap_words=overlap_words):
            chunks.append({
                "chunk_id": f"{slug}_{counter:03d}",
                "text": " ".join(piece),
                "source_name": source_name,
                "url": url,
                "section": sec_title,
                "category": category,
                "retrieved_date": date_str,
            })
            counter += 1
    return chunks


def compute_chunks_hash(chunks: list[dict]) -> str:
    """Compute stable SHA-256 hash over chunks.json contents to detect drift."""
    canonical = json.dumps(chunks, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_index_artifacts(chunks: list[dict], index_dir: Path, embedding_model: str | None = None) -> dict:
    """Persist chunks.json, FAISS IndexFlatIP (if available), and manifest.json."""
    index_dir = Path(index_dir).resolve()
    index_dir.mkdir(parents=True, exist_ok=True)
    model_name = embedding_model or os.getenv("RAG_EMBEDDING_MODEL", DEFAULT_MODEL)

    chunks_path = index_dir / "chunks.json"
    chunks_path.write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")

    content_hash = compute_chunks_hash(chunks)
    faiss_built = False
    dimension = 0

    vectors = embed_texts([c["text"] for c in chunks], model_name=model_name)
    if vectors is not None and len(chunks) > 0:
        try:
            import faiss
            import numpy as np

            arr = np.asarray(vectors, dtype="float32")
            faiss.normalize_L2(arr)
            dimension = int(arr.shape[1])
            index = faiss.IndexFlatIP(dimension)
            index.add(arr)
            faiss.write_index(index, str(index_dir / "medical.faiss"))
            faiss_built = True
        except ImportError:
            logger.warning("faiss package unavailable; wrote chunks.json without medical.faiss.")

    manifest = {
        "chunk_count": len(chunks),
        "content_hash": content_hash,
        "embedding_model": model_name,
        "dimension": dimension,
        "faiss_built": faiss_built,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (index_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "chunks": len(chunks),
        "faiss_built": faiss_built,
        "content_hash": content_hash,
        "index_dir": str(index_dir),
    }


def ingest(sources_path: Path | None = None, index_dir: Path | None = None, timeout: float = 15.0) -> dict:
    """Fetch verified official sources, chunk text by headings, and build FAISS + manifest."""
    sources = load_sources(sources_path)
    allowed_domains = build_domain_allowlist(sources)
    target_dir = Path(index_dir).resolve() if index_dir else default_index_dir()
    today = datetime.now(timezone.utc).date().isoformat()

    all_chunks: list[dict] = []
    source_results: list[dict] = []

    for src in sources:
        name = str(src.get("name") or "").strip()
        url = str(src.get("url") or "").strip()
        category = str(src.get("category") or "general").strip()
        if src.get("verified") is False:
            logger.warning("Skipping unverified source %s (%s)", name, url)
            source_results.append({"name": name, "url": url, "status": "skipped_unverified", "chunks": 0})
            continue
        if category not in ALLOWED_CATEGORIES:
            logger.warning("Unexpected category '%s' on source %s", category, name)

        try:
            html, final_url = fetch_url(url, allowed_domains=allowed_domains, timeout=timeout)
            page_chunks = clean_and_chunk_html(
                html=html,
                source_name=name,
                url=final_url,
                category=category,
                retrieved_date=today,
            )
            all_chunks.extend(page_chunks)
            source_results.append({"name": name, "url": final_url, "status": "ok", "chunks": len(page_chunks)})
            logger.info("Ingested %d chunks from %s (%s)", len(page_chunks), name, final_url)
        except Exception as exc:
            logger.warning("Failed ingesting %s (%s): %s", name, url, exc)
            source_results.append({"name": name, "url": url, "status": f"error: {exc}", "chunks": 0})

    if not all_chunks:
        raise RuntimeError("Ingestion produced 0 chunks across all sources; aborting index update.")

    summary = build_index_artifacts(all_chunks, target_dir)
    summary["sources"] = source_results
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(json.dumps(ingest(), indent=2))
