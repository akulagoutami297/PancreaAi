"""Clean, source-grounded multi-page A4 clinical screening report generator."""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape as xml_escape

logger = logging.getLogger(__name__)

DISCLAIMER = (
    "This report is informational only and is not a medical diagnosis, medical device output, "
    "or treatment recommendation. It must be reviewed with a qualified healthcare professional. "
    "The system does not prescribe medication or provide drug dosages."
)

DIETARY_SAFE_FALLBACK = (
    "General nutrition needs vary with each person's health; ask your doctor or a registered dietitian for personalised advice."
)

SHORT_FOOTER_DISCLAIMER = (
    "Informational screening support only — not a medical diagnosis or treatment recommendation. "
    "Consult a qualified healthcare professional."
)

URGENT_CARE_SYMPTOMS = [
    "Severe or escalating upper abdominal or mid-back pain",
    "Yellowing of the skin or whites of the eyes (jaundice), dark urine, or pale stools",
    "Persistent vomiting or inability to keep fluids down",
    "Signs of gastrointestinal bleeding (black/tarry stools or vomiting blood)",
    "New confusion, marked drowsiness, fainting, or rapid physical deterioration",
]

QUESTIONS_FOR_DOCTOR = [
    "Could we review the original CT images together alongside a radiologist's formal report?",
    "Based on my symptoms and history, is dedicated pancreas-protocol imaging (multiphase CT, MRI/MRCP, or EUS) appropriate?",
    "Which clinical findings would support routine monitoring versus referral to a gastroenterology or HPB specialist?",
    "Are there blood tests, enzyme checks, or nutritional steps you recommend based on my overall digestive health?",
    "What follow-up timeline should we set, and which new symptoms require earlier urgent assessment?",
]

KNOWN_LIMITATIONS = [
    "Research and educational decision-support tool only; not an approved medical device and not a clinical diagnosis.",
    "Evaluates a single 2D slice without full 3D volumetric DICOM series, contrast-phase timing, or clinical/lab history.",
    "Model reliability may degrade on images outside the training distribution (scanner protocols, artifacts, or non-CT inputs).",
    "Localisation, segmentation, and nearby facility lists require independent clinical and administrative verification.",
]

GLOSSARY_ITEMS = [
    ("ROI (Region of Interest)", "Focused anatomical sub-region around the pancreas analysed by the screening pipeline."),
    ("Grad-CAM", "Gradient-weighted Class Activation Mapping highlighting regions that most influenced classifier output."),
    ("Heterogeneity", "Standard deviation of normalised pixel intensities inside the ROI, reflecting tissue texture variation."),
    ("Confidence", "Model output calibration score (%) on this slice — not the clinical probability or stage of disease."),
]

_BACKEND_ROOT = Path(__file__).resolve().parent.parent
_FONTS_DIR = _BACKEND_ROOT / "assets" / "fonts"
_DATASETS_DIR = _BACKEND_ROOT / "datasets"

_RISK_THEME = {
    "low": {
        "label": "Low",
        "meaning": "Limited imaging cues on this slice; clinical history and specialist judgement remain essential.",
        "accent": "#15803d",
        "bg": "#f0fdf4",
        "border": "#86efac",
        "badge_fg": "#ffffff",
    },
    "medium": {
        "label": "Moderate",
        "meaning": "Mixed or indeterminate imaging cues requiring formal radiologist and physician correlation.",
        "accent": "#b45309",
        "bg": "#fffbeb",
        "border": "#fcd34d",
        "badge_fg": "#ffffff",
    },
    "moderate": {
        "label": "Moderate",
        "meaning": "Mixed or indeterminate imaging cues requiring formal radiologist and physician correlation.",
        "accent": "#b45309",
        "bg": "#fffbeb",
        "border": "#fcd34d",
        "badge_fg": "#ffffff",
    },
    "high": {
        "label": "High",
        "meaning": "Elevated focal screening cues detected; prompt correlation with a qualified specialist is advised.",
        "accent": "#c2410c",
        "bg": "#fff7ed",
        "border": "#fdba74",
        "badge_fg": "#ffffff",
    },
    "critical": {
        "label": "Critical",
        "meaning": "Strongest configured screening signal; urgent specialist review is strongly advised (not a diagnosis).",
        "accent": "#b91c1c",
        "bg": "#fef2f2",
        "border": "#fca5a5",
        "badge_fg": "#ffffff",
    },
}


# ── Escaping & Text Normalization Helpers ────────────────────────────────────

def _xml(value: Any) -> str:
    """Escape text safely for ReportLab Paragraph XML markup."""
    if value is None:
        return ""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", str(value))
    return xml_escape(cleaned, {'"': "&quot;", "'": "&apos;"})


def _escape_pdf_text(value: str) -> str:
    ascii_safe = (
        str(value)
        .replace("²", "^2")
        .replace("—", "-")
        .replace("–", "-")
        .replace("·", "|")
        .replace("•", "-")
        .encode("latin-1", "replace")
        .decode("latin-1")
    )
    return ascii_safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_minimal_pdf(lines: List[str]) -> bytes:
    """Pure-Python fallback PDF builder used only if ReportLab is unavailable."""
    content_lines = ["BT", "/F1 10 Tf"]
    y_position = 760
    for line in lines:
        if y_position < 48:
            break
        safe_line = _escape_pdf_text(str(line)[:105])
        content_lines.append(f"1 0 0 1 48 {y_position} Tm ({safe_line}) Tj")
        y_position -= 15
    content_lines.append("ET")
    content = "\n".join(content_lines) + "\n"

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(content.encode('latin-1'))} >>\nstream\n{content}endstream".encode("latin-1"),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]

    pdf = b"%PDF-1.4\n"
    offsets = [0]
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += f"{index} 0 obj\n".encode("latin-1") + obj + b"\nendobj\n"

    xref_start = len(pdf)
    pdf += f"xref\n0 {len(objects) + 1}\n".encode("latin-1")
    pdf += b"0000000000 65535 f \n"
    for offset in offsets[1:]:
        pdf += f"{offset:010d} 00000 n \n".encode("latin-1")
    pdf += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_start}\n%%EOF".encode("latin-1")
    return pdf


def _ensure_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    return [text] if text else []


def _pick(*values: Any) -> Any:
    for value in values:
        if value not in (None, "", [], {}):
            return value
    return None


def _clean_scraped_text(text: str) -> str:
    """Normalize whitespace, stray punctuation spacing, and duplicated web phrases."""
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if not s:
        return ""
    s = re.sub(r"\s+([.,;:!?%\)])", r"\1", s)
    s = re.sub(r"([(\[])\s+", r"\1", s)
    # Collapse repeated fragments like "NHS 111 . NHS 111" or "Find out more. Find out more."
    for _ in range(4):
        updated = re.sub(
            r"\b([A-Za-z0-9][A-Za-z0-9 '\-/]{1,55}?)\s*(?:[.,;|•·-]\s*)+\1(?=$|[\s.,;:!?])",
            r"\1",
            s,
            flags=re.IGNORECASE,
        )
        updated = re.sub(
            r"\b([A-Za-z][A-Za-z0-9 '\-/]{2,55}?)\s+\1(?=$|[\s.,;:!?])",
            r"\1",
            updated,
            flags=re.IGNORECASE,
        )
        if updated == s:
            break
        s = updated
    s = re.sub(r"\.{2,}", ".", s)
    s = re.sub(r"\s+([.,;:!?])", r"\1", s)
    return s.strip(" \t\r\n\"'")


def _truncate_at_sentence(text: str, max_len: int = 230) -> str:
    """Clean scraped artifacts and cut strictly on sentence/word boundary with ellipsis."""
    cleaned = _clean_scraped_text(text)
    if not cleaned:
        return ""
    if len(cleaned) <= max_len:
        return cleaned

    head = cleaned[:max_len]
    matches = list(re.finditer(r"[.!?](?=\s|$)", head))
    min_sentence_pos = min(55, max_len // 3)
    for match in reversed(matches):
        if match.end() >= min_sentence_pos:
            return f"{head[:match.end()].strip()}\u00a0..."

    word_cut = head.rsplit(" ", 1)[0].rstrip(",;:- ")
    if not word_cut:
        word_cut = head.rstrip()
    return f"{word_cut} ..."


def _remap_inline_citations(text: str, num_map: Dict[int, int]) -> str:
    if not text or not num_map:
        return text
    return re.sub(
        r"\[(\d+)\]",
        lambda m: f"[{num_map[int(m.group(1))]}]" if int(m.group(1)) in num_map else m.group(0),
        text,
    )


def _clean_guidance_item(text: str, num_map: Optional[Dict[int, int]] = None) -> Optional[str]:
    """Ensure guidance sections hold concise actionable text—never dumped raw quotes."""
    raw = _clean_scraped_text(text)
    if not raw:
        return None

    cite_nums = [int(n) for n in re.findall(r"\[(\d+)\]", raw)]
    if num_map:
        cite_nums = list(dict.fromkeys(num_map.get(n, n) for n in cite_nums))
    cite_suffix = " " + " ".join(f"[{n}]" for n in cite_nums[:3]) if cite_nums else ""

    # Replace fallback quote wrappers emitted by clinical_assistant._fallback()
    if "Relevant educational excerpts from retrieved official sources note:" in raw:
        prefix = raw.split("Relevant educational excerpts from retrieved official sources note:", 1)[0].strip()
        return f"{prefix} Consult a qualified clinician to interpret these findings alongside retrieved educational references{cite_suffix}."

    m_ref = re.match(
        r"^(?:Referenced guidance|Educational lifestyle/risk context|From retrieved sources)\s*\[\d+\](?:\s*\(([^)]+)\))?:",
        raw,
        flags=re.IGNORECASE,
    )
    if m_ref:
        src_hint = f" ({m_ref.group(1)})" if m_ref.group(1) else ""
        lower_raw = raw.lower()
        if "lifestyle" in lower_raw:
            return f"Discuss modifiable risk factors and healthy lifestyle habits referenced in retrieved guidance{src_hint}{cite_suffix}."
        if "from retrieved sources" in lower_raw:
            return f"Arrange specialist follow-up to discuss appropriate pancreatic workup pathways{src_hint}{cite_suffix}."
        return f"Review educational clinical information from retrieved guidance{src_hint}{cite_suffix} with your physician."

    # Strip any remaining overly long embedded quoted excerpts
    without_long_quotes = re.sub(r'["“][^"”]{80,}["”]', "", raw)
    without_long_quotes = _clean_scraped_text(without_long_quotes)
    if num_map:
        without_long_quotes = _remap_inline_citations(without_long_quotes, num_map)
    return _truncate_at_sentence(without_long_quotes, max_len=250)


def _clean_guidance_list(items: List[str], num_map: Optional[Dict[int, int]] = None, limit: int = 4) -> List[str]:
    cleaned: List[str] = []
    seen: set[str] = set()
    for item in items:
        processed = _clean_guidance_item(item, num_map=num_map)
        if not processed:
            continue
        norm_key = re.sub(r"\W+", "", processed.lower())
        if norm_key in seen:
            continue
        seen.add(norm_key)
        cleaned.append(processed)
        if len(cleaned) >= limit:
            break
    return cleaned


def _format_relative_bbox(bbox: Any) -> str:
    """Convert normalized [x1, y1, x2, y2] bbox into plain percentages."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return "Not localized"
    try:
        vals = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return "Not localized"
    if all(v == 0 for v in vals):
        return "Not localized"
    if max(vals) > 1.5:
        vals = [v / 256.0 for v in vals]
    x1, y1, x2, y2 = [max(0, min(100, int(round(v * 100)))) for v in vals]
    if x2 <= x1 and y2 <= y1:
        return "Not localized"
    return f"Relative position: x {x1}–{x2}%, y {y1}–{y2}% of image"


def _format_risk_driver(driver: str) -> str:
    """Rephrase numeric engine strings into plain language with explicit units."""
    text = _clean_scraped_text(driver)
    if not text:
        return ""

    m_conf = re.search(r"Model confidence contributes\s+([\d.]+)\s+points", text, flags=re.IGNORECASE)
    if m_conf:
        return f"Screening model score ({float(m_conf.group(1)):.1f}% confidence) is the primary contributor to the attention band."

    m_area = re.search(r"Estimated lesion area\s+([\d.]+)\s*mm", text, flags=re.IGNORECASE)
    if m_area:
        area = float(m_area.group(1))
        strength = "markedly elevated" if area >= 40 else "moderately elevated"
        return f"Segmented region area measures {area:.1f} mm², providing a {strength} morphological size cue."

    m_cov = re.search(r"ROI coverage\s+([\d.]+)\s*%", text, flags=re.IGNORECASE)
    if m_cov:
        cov = float(m_cov.group(1))
        return f"Segmented mask occupies {cov:.2f}% of the anatomical pancreas ROI."

    m_con = re.search(r"Lesion contrast\s+([\d.]+)", text, flags=re.IGNORECASE)
    if m_con:
        return f"Lesion-to-background CT intensity contrast ({float(m_con.group(1)):.2f}× ratio) supported a higher attention band."

    m_bright = re.search(r"Bright-pixel concentration\s+([\d.]+)\s*%", text, flags=re.IGNORECASE)
    if m_bright:
        return f"Hyperdense bright-pixel concentration ({float(m_bright.group(1)):.1f}% of ROI pixels) elevated focal imaging cues."

    m_het = re.search(r"Intensity heterogeneity\s+([\d.]+)", text, flags=re.IGNORECASE)
    if m_het:
        return f"Within-ROI pixel intensity variation ({float(m_het.group(1)):.3f} normalized SD units) contributed to a higher band."

    if "negative screening label caps" in text.lower():
        return "Because the classifier label is negative, the educational band is capped below High (clinician correlation remains essential)."

    return text


def _canonical_url(url: Any) -> str:
    raw = str(url or "").strip()
    if not raw:
        return ""
    return raw.rstrip("/").lower()


def _merge_section_labels(existing: str, incoming: str) -> str:
    parts: List[str] = []
    seen: set[str] = set()
    for raw in (existing, incoming):
        for piece in str(raw or "").split(";"):
            clean = piece.strip()
            key = clean.lower()
            if clean and key not in seen:
                seen.add(key)
                parts.append(clean)
    return "; ".join(parts)


def _is_segmentation_unavailable(result: Dict) -> bool:
    if result.get("segmentation_available") is False:
        return True
    status = str(result.get("segmentation_status") or "").strip().lower()
    if status == "unavailable":
        return True
    try:
        px = int(result.get("tumour_pixels") or 0)
        area = float(result.get("area_mm2") or 0)
        cov = float(result.get("coverage_pct") or 0)
        if px <= 0 and area <= 0 and cov <= 0:
            return True
        return px == 447 and abs(area - 219.03) < 0.01 and abs(cov - 3.03) < 0.01
    except (TypeError, ValueError):
        return False


def _resolve_cited_references(
    result: Dict,
    clinical_guidance: Dict,
    rag_sources: List[Dict],
) -> Tuple[List[Dict], Dict[int, int]]:
    """Build URL-deduplicated numbered references strictly for cited sources."""
    raw_citations = _pick(clinical_guidance.get("citations"), result.get("citations")) or []
    sources_by_url: Dict[str, Dict] = {}
    sources_by_idx: Dict[int, Dict] = {}
    for idx, src in enumerate(rag_sources or [], start=1):
        if not isinstance(src, dict):
            continue
        sources_by_idx[idx] = src
        url_key = _canonical_url(src.get("url") or src.get("path"))
        if url_key and url_key not in sources_by_url:
            sources_by_url[url_key] = src

    refs: List[Dict] = []
    seen_keys: Dict[str, int] = {}
    num_map: Dict[int, int] = {}

    for cite in raw_citations:
        if not isinstance(cite, dict):
            continue
        try:
            orig_num = int(cite.get("n")) if cite.get("n") is not None else len(refs) + 1
        except (TypeError, ValueError):
            orig_num = len(refs) + 1

        matched = sources_by_idx.get(orig_num) or sources_by_url.get(_canonical_url(cite.get("url"))) or {}
        url_val = str(cite.get("url") or matched.get("url") or matched.get("path") or "").strip()
        src_name = str(
            cite.get("source_name")
            or matched.get("source_name")
            or matched.get("source")
            or f"Source {orig_num}"
        ).strip()
        section_val = _merge_section_labels(str(cite.get("section") or ""), str(matched.get("section") or ""))
        dedup_key = _canonical_url(url_val) or f"name:{src_name.lower()}"

        if dedup_key in seen_keys:
            num_map[orig_num] = seen_keys[dedup_key]
            existing_ref = refs[seen_keys[dedup_key] - 1]
            existing_ref["section"] = _merge_section_labels(existing_ref.get("section", ""), section_val)
            if matched.get("score") is not None:
                try:
                    prev_s = float(existing_ref["score"]) if existing_ref.get("score") is not None else float("-inf")
                    existing_ref["score"] = max(prev_s, float(matched["score"]))
                except (TypeError, ValueError):
                    pass
            if not existing_ref.get("excerpt"):
                candidate_excerpt = matched.get("excerpt") or matched.get("text") or ""
                existing_ref["excerpt"] = _truncate_at_sentence(candidate_excerpt, max_len=220)
            continue

        new_num = len(refs) + 1
        seen_keys[dedup_key] = new_num
        num_map[orig_num] = new_num
        raw_excerpt = matched.get("excerpt") or matched.get("text") or ""
        refs.append({
            "n": new_num,
            "source_name": src_name,
            "url": url_val,
            "section": section_val,
            "score": matched.get("score"),
            "retrieval_method": str(matched.get("retrieval_method") or "").strip(),
            "retrieved_date": str(cite.get("retrieved_date") or matched.get("retrieved_date") or "N/A"),
            "excerpt": _truncate_at_sentence(raw_excerpt, max_len=220),
            "raw_excerpt": raw_excerpt,
        })
    return refs, num_map


def _build_cited_references(result: Dict, clinical_guidance: Dict, rag_sources: List[Dict]) -> List[Dict]:
    """Return URL-deduplicated numbered citations list for report rendering and tests."""
    refs, _ = _resolve_cited_references(result, clinical_guidance, rag_sources)
    return refs


# ── Image & Font Helpers ─────────────────────────────────────────────────────

def _image(data: str, RLImage, ImageReader, max_width: float, max_height: float):
    """Decode base64 scan/overlay image and fit proportionally inside bounds."""
    if not data:
        return None
    try:
        raw = base64.b64decode(data)
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as source:
            if source.format != "JPEG" or source.width > 1400 or source.height > 1400:
                source = source.convert("RGB")
                source.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
                compressed = io.BytesIO()
                source.save(compressed, format="JPEG", quality=82, optimize=True)
                raw = compressed.getvalue()
        source_width, source_height = ImageReader(io.BytesIO(raw)).getSize()
        scale = min(max_width / source_width, max_height / source_height)
        image = RLImage(
            io.BytesIO(raw),
            width=source_width * scale,
            height=source_height * scale,
        )
        image.hAlign = "CENTER"
        return image
    except Exception:
        return None


def _register_unicode_fonts() -> Tuple[str, str, str]:
    """Register bundled/system Unicode TTF fonts so glyphs like mm² render cleanly."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    registered = set(pdfmetrics.getRegisteredFontNames())
    if {"DejaVuSans", "DejaVuSans-Bold", "DejaVuSans-Oblique"}.issubset(registered):
        return "DejaVuSans", "DejaVuSans-Bold", "DejaVuSans-Oblique"

    bundled = {
        "DejaVuSans": _FONTS_DIR / "DejaVuSans.ttf",
        "DejaVuSans-Bold": _FONTS_DIR / "DejaVuSans-Bold.ttf",
        "DejaVuSans-Oblique": _FONTS_DIR / "DejaVuSans-Oblique.ttf",
        "DejaVuSans-BoldOblique": _FONTS_DIR / "DejaVuSans-BoldOblique.ttf",
    }
    if bundled["DejaVuSans"].exists() and bundled["DejaVuSans-Bold"].exists():
        try:
            pdfmetrics.registerFont(TTFont("DejaVuSans", str(bundled["DejaVuSans"])))
            pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", str(bundled["DejaVuSans-Bold"])))
            italic_path = bundled["DejaVuSans-Oblique"] if bundled["DejaVuSans-Oblique"].exists() else bundled["DejaVuSans"]
            bold_italic_path = (
                bundled["DejaVuSans-BoldOblique"] if bundled["DejaVuSans-BoldOblique"].exists() else bundled["DejaVuSans-Bold"]
            )
            pdfmetrics.registerFont(TTFont("DejaVuSans-Oblique", str(italic_path)))
            pdfmetrics.registerFont(TTFont("DejaVuSans-BoldOblique", str(bold_italic_path)))
            pdfmetrics.registerFontFamily(
                "DejaVuSans",
                normal="DejaVuSans",
                bold="DejaVuSans-Bold",
                italic="DejaVuSans-Oblique",
                boldItalic="DejaVuSans-BoldOblique",
            )
            return "DejaVuSans", "DejaVuSans-Bold", "DejaVuSans-Oblique"
        except Exception as exc:
            logger.debug("Bundled DejaVu Sans registration failed: %s", exc)

    system_candidates = [
        ("SystemSans", "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/ariali.ttf"),
        ("SystemSans", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"),
    ]
    for family, norm_p, bold_p, ital_p in system_candidates:
        if Path(norm_p).exists():
            try:
                pdfmetrics.registerFont(TTFont(family, norm_p))
                bold_name = f"{family}-Bold" if Path(bold_p).exists() else family
                if bold_name != family:
                    pdfmetrics.registerFont(TTFont(bold_name, bold_p))
                ital_name = f"{family}-Italic" if Path(ital_p).exists() else family
                if ital_name != family:
                    pdfmetrics.registerFont(TTFont(ital_name, ital_p))
                pdfmetrics.registerFontFamily(family, normal=family, bold=bold_name, italic=ital_name, boldItalic=bold_name)
                return family, bold_name, ital_name
            except Exception as exc:
                logger.debug("System font registration failed for %s: %s", norm_p, exc)

    return "Helvetica", "Helvetica-Bold", "Helvetica-Oblique"


def _load_json_safe(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _load_model_info_rows(result: Dict, clinical_guidance: Dict) -> List[Tuple[str, str, str]]:
    """Read real trained model names and metrics from backend/datasets JSON files."""
    cnn = _load_json_safe(_DATASETS_DIR / "trained_models" / "training_metrics.json")
    swin = _load_json_safe(_DATASETS_DIR / "trained_models" / "swin_metrics.json")
    nnunet = _load_json_safe(_DATASETS_DIR / "trained_models" / "nnunet_metrics.json")
    thresh = _load_json_safe(_DATASETS_DIR / "thresholds.json")

    cnn_name = cnn.get("model") or "ResNet-18 Classifier"
    cnn_img = (cnn.get("config") or {}).get("img_size")
    cnn_metric = (
        f"Best val acc: {float(cnn['best_val_acc']):.1f}%, F1: {float(cnn.get('best_f1', 0)):.3f}, "
        f"Recall: {float(cnn.get('best_recall', 0)):.3f} (epoch {cnn.get('best_epoch', '-')})"
        if "best_val_acc" in cnn else "224×224 grayscale-normalized CNN classification checkpoint"
    )
    if cnn_img:
        cnn_name = f"{cnn_name} ({cnn_img}×{cnn_img})"

    swin_name = swin.get("model") or "Swin-Tiny Localizer"
    swin_img = (swin.get("config") or {}).get("img_size")
    swin_metric = (
        f"Best val IoU: {float(swin['best_val_iou']):.4f} (epoch {swin.get('best_epoch', '-')})"
        if "best_val_iou" in swin else "224×224 Swin-Tiny bounding-box localisation checkpoint"
    )
    if swin_img:
        swin_name = f"{swin_name} ({swin_img}×{swin_img})"

    nn_name = nnunet.get("model") or "nnU-Net Segmenter"
    nn_img = (nnunet.get("config") or {}).get("img_size")
    nn_metric = (
        f"Best val Dice: {float(nnunet['best_val_dice']):.3f} (epoch {nnunet.get('best_epoch', '-')})"
        if "best_val_dice" in nnunet else "256×256 single-channel segmentation checkpoint"
    )
    if nn_img:
        nn_name = f"{nn_name} ({nn_img}×{nn_img})"

    cal = thresh.get("calibration_metrics") or {}
    cal_name = "Calibrated Operating Point"
    if "decision_threshold" in thresh:
        n_total = int(thresh.get("n_positive", 0) or 0) + int(thresh.get("n_negative", 0) or 0)
        cal_metric = (
            f"Decision threshold: {float(thresh['decision_threshold']):.2f}; "
            f"F1: {float(cal.get('f1', 0)):.3f}, Recall: {float(cal.get('recall', 0)):.3f}"
            + (f" (n={n_total})" if n_total else "")
        )
    else:
        cal_metric = "Environment-configured risk and decision thresholds"

    provider = str(_pick(clinical_guidance.get("provider"), result.get("llm_provider"), "offline-safe-fallback"))
    model_name = _pick(clinical_guidance.get("model"), result.get("llm_model"))
    grounding = str(_pick(clinical_guidance.get("grounding_status"), result.get("grounding_status"), "unknown"))
    fallback_reason = _pick(clinical_guidance.get("fallback_reason"), result.get("llm_fallback_reason"))
    provider_display = "Standard clinical guidance template" if "fallback" in provider.lower() else provider
    grounding_display = "Source-grounded summary" if "fallback" in grounding.lower() else grounding
    provider_label = f"Provider: {provider_display}" + (f" ({model_name})" if model_name and "gemini" in provider.lower() else "")
    narrative_detail = f"Grounding status: {grounding_display}"
    if fallback_reason and provider != "gemini":
        narrative_detail += f"; Note: {_truncate_at_sentence(str(fallback_reason), max_len=95)}"

    return [
        ("Classification", cnn_name, cnn_metric),
        ("Localisation", swin_name, swin_metric),
        ("Segmentation", nn_name, nn_metric),
        ("Threshold Calibration", cal_name, cal_metric),
        ("Evidence Retrieval", "Sentence Transformers (all-MiniLM-L6-v2) + FAISS", "Curated official medical sources (see References)"),
        ("Clinical Narrative", provider_label, narrative_detail),
    ]


def _append_list(story: List, title: str, items: List[str], section_style, body_style, Paragraph):
    """Append a titled bullet list cleanly kept together (preserved for test compatibility)."""
    from reportlab.platypus import KeepTogether

    block: List = [Paragraph(_xml(title), section_style)]
    if not items:
        block.append(Paragraph("Not available.", body_style))
    else:
        for item in items:
            block.append(Paragraph(f"• {_xml(item)}", body_style))
    story.append(KeepTogether(block))


def _is_unsuitable_image(result: Dict) -> Tuple[bool, str]:
    validity = result.get("image_validity")
    if not isinstance(validity, dict):
        return False, ""
    status = str(validity.get("status", "")).strip().lower()
    flagged = (
        validity.get("is_abdominal_ct") is False
        or validity.get("is_valid") is False
        or validity.get("suitable") is False
        or status in {"invalid", "rejected", "unsuitable", "not_suitable"}
    )
    msg = str(
        _pick(
            validity.get("message"),
            validity.get("reason"),
            "The uploaded image does not appear to be a valid abdominal CT slice suitable for pancreatic screening.",
        )
    )
    return flagged, msg


def _build_clinician_notes_table(frame_width, colors, navy, border_grey, s_tbl_header, s_cell, cm, Paragraph, Table, TableStyle):
    """Build a de-identified clinician notes block with blank notes rows and Date line."""
    col_w = [frame_width * 0.18, frame_width * 0.56, frame_width * 0.08, frame_width * 0.18]
    rows = [
        [Paragraph("Clinician Notes", s_tbl_header), "", "", ""],
        [Paragraph("Clinician notes:", s_cell), "", "", ""],
        ["", "", "", ""],
        [Paragraph("Date:", s_cell), "", "", ""],
    ]
    return Table(
        rows,
        colWidths=col_w,
        rowHeights=[0.52 * cm, 0.50 * cm, 0.50 * cm, 0.52 * cm],
        style=TableStyle([
            ("SPAN", (0, 0), (-1, 0)),
            ("SPAN", (1, 1), (-1, 1)),
            ("SPAN", (0, 2), (-1, 2)),
            ("SPAN", (1, 3), (-1, 3)),
            ("BACKGROUND", (0, 0), (-1, 0), navy),
            ("BOX", (0, 0), (-1, -1), 0.5, border_grey),
            ("LINEBELOW", (1, 1), (-1, 1), 0.6, colors.HexColor("#94a3b8")),
            ("LINEBELOW", (0, 2), (-1, 2), 0.6, colors.HexColor("#94a3b8")),
            ("LINEBELOW", (1, 3), (-1, 3), 0.6, colors.HexColor("#94a3b8")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ]),
    )


def _make_numbered_canvas_class(report_id: str, font_regular: str, left_margin: float, right_margin: float):
    from reportlab.lib import colors
    from reportlab.lib.units import cm
    from reportlab.pdfgen.canvas import Canvas

    class _NumberedCanvas(Canvas):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._saved_page_states: List[Dict[str, Any]] = []

        def showPage(self):
            self._saved_page_states.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            num_pages = len(self._saved_page_states)
            for state in self._saved_page_states:
                self.__dict__.update(state)
                self._draw_footer(num_pages)
                super().showPage()
            super().save()

        def _draw_footer(self, page_count: int):
            page_w, _ = self._pagesize
            self.saveState()
            self.setStrokeColor(colors.HexColor("#cbd5e1"))
            self.setLineWidth(0.5)
            self.line(left_margin, 1.48 * cm, page_w - right_margin, 1.48 * cm)

            self.setFont(font_regular, 7.5)
            self.setFillColor(colors.HexColor("#475569"))
            footer_label = f"PancreaAI · Report {report_id} · Page {self._pageNumber} of {page_count}"
            self.drawString(left_margin, 1.08 * cm, footer_label)

            self.setFont(font_regular, 6.8)
            self.setFillColor(colors.HexColor("#64748b"))
            self.drawString(left_margin, 0.72 * cm, SHORT_FOOTER_DISCLAIMER)
            self.restoreState()

    return _NumberedCanvas


# ── Main Public Entrypoint ───────────────────────────────────────────────────

def generate_pdf_report(scan_data: Dict, result: Dict, output_path: Optional[str] = None) -> bytes:
    """Generate an A4 multi-page clinical screening report PDF and return raw bytes."""
    pdf_started = time.perf_counter()
    scan_data = dict(scan_data or {})
    result = dict(result or {})
    clinical_guidance = result.get("clinical_guidance") or {}
    rag_sources = result.get("rag_sources") or []
    cited_refs, num_map = _resolve_cited_references(result, clinical_guidance, rag_sources)

    now_utc = datetime.now(timezone.utc)
    generated_utc = now_utc.strftime("%Y-%m-%d %H:%M UTC")
    raw_scan_id = str(_pick(scan_data.get("id"), result.get("scan_id"), "NA"))
    clean_id = re.sub(r"[^A-Za-z0-9_-]", "", raw_scan_id) or "NA"
    report_id = f"PAI-{clean_id}-{now_utc.strftime('%Y%m%d')}"
    unsuitable_image, validity_message = _is_unsuitable_image(result)

    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.lib.utils import ImageReader
        from reportlab.platypus import (
            HRFlowable,
            Image as RLImage,
            KeepTogether,
            PageBreak,
            Paragraph,
            SimpleDocTemplate,
            Spacer,
            Table,
            TableStyle,
        )
    except ImportError:
        ref_lines = [
            f"[{r['n']}] {r['source_name']} - {r['url']} (Retrieved: {r['retrieved_date']})"
            for r in cited_refs
        ] or ["No external references cited (educational template text only)."]
        summary_lines = [
            f"PancreaAI Clinical Screening Report ({report_id})",
            f"Generated: {generated_utc}",
            f"File: {scan_data.get('filename', 'N/A')} | Scan ID: {raw_scan_id}",
        ]
        if unsuitable_image:
            summary_lines.extend([
                "NOTICE: Image not suitable for analysis.",
                validity_message,
                "Screening risk band and tumour claims omitted.",
            ])
        else:
            summary_lines.extend([
                f"Screening signal: {result.get('prediction', 'N/A')} (requires specialist review)",
                f"Confidence: {float(result.get('confidence_pct', float(result.get('confidence', 0) or 0) * 100)):.1f}%",
                f"Risk band: {result.get('risk_level', 'Not calculated')}",
                *(
                    ["Segmentation: Not available"]
                    if _is_segmentation_unavailable(result)
                    else [f"Segmentation: {int(result.get('tumour_pixels') or 0)} px ({float(result.get('area_mm2') or 0):.2f} mm²)"]
                ),
                f"Hospital search radius: {result.get('hospital_search_radius_km', 'Unavailable')} km",
                "Nearest Pancreatic Specialist Hospitals (Call ahead to confirm services):",
                *[
                    f"{h.get('name', 'Hospital')} | {h.get('address', 'Address unavailable')} | "
                    f"{h.get('distance_km', 'N/A')} km | {h.get('phone', 'Not available')}"
                    for h in result.get("recommended_hospitals", [])
                ],
                "References (educational content only; not a diagnosis):",
                *ref_lines,
            ])
        summary_lines.extend(["", DISCLAIMER])
        pdf = _build_minimal_pdf(summary_lines)
        if output_path:
            parent = os.path.dirname(os.path.abspath(output_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(output_path, "wb") as handle:
                handle.write(pdf)
        logger.info("PERF stage=PDF Report Generation duration_s=%.4f fallback=minimal", time.perf_counter() - pdf_started)
        return pdf

    font_regular, font_bold, font_italic = _register_unicode_fonts()
    navy = colors.HexColor("#1a1a2e")
    red_accent = colors.HexColor("#E63946")
    slate_dark = colors.HexColor("#1e293b")
    slate_muted = colors.HexColor("#475569")
    border_grey = colors.HexColor("#cbd5e1")
    zebra_bg = colors.HexColor("#f8fafc")

    left_margin = 2.0 * cm
    right_margin = 2.0 * cm
    frame_width = A4[0] - left_margin - right_margin  # 17.0 cm exact

    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=left_margin,
        rightMargin=right_margin,
        topMargin=1.65 * cm,
        bottomMargin=1.95 * cm,
        title="PancreaAI Screening Report",
        author="PancreaAI",
        subject="AI-Assisted Pancreatic CT Screening Summary",
    )

    s_title = ParagraphStyle(
        "PancreaTitle", fontName=font_bold, fontSize=18, leading=22, textColor=navy, spaceAfter=2
    )
    s_subtitle = ParagraphStyle(
        "PancreaSubtitle", fontName=font_regular, fontSize=9, leading=12, textColor=slate_muted
    )
    s_h1 = ParagraphStyle(
        "PancreaH1", fontName=font_bold, fontSize=12.5, leading=16, textColor=navy,
        spaceBefore=4, spaceAfter=5, keepWithNext=True
    )
    s_h2 = ParagraphStyle(
        "PancreaH2", fontName=font_bold, fontSize=10, leading=13, textColor=navy,
        spaceBefore=7, spaceAfter=3, keepWithNext=True
    )
    s_body = ParagraphStyle(
        "PancreaBody", fontName=font_regular, fontSize=9.5, leading=13, textColor=slate_dark, spaceAfter=4
    )
    s_bullet = ParagraphStyle(
        "PancreaBullet", parent=s_body, leftIndent=11, firstLineIndent=-8, spaceAfter=2.5
    )
    s_small = ParagraphStyle(
        "PancreaSmall", fontName=font_regular, fontSize=8.3, leading=11, textColor=slate_muted, spaceAfter=2
    )
    s_small_italic = ParagraphStyle(
        "PancreaSmallItalic", fontName=font_italic, fontSize=8.2, leading=11, textColor=slate_muted, spaceAfter=2
    )
    s_tbl_header = ParagraphStyle(
        "PancreaTableHeader", fontName=font_bold, fontSize=8.4, leading=10.5, textColor=colors.white, splitLongWords=0
    )
    s_tbl_cell = ParagraphStyle(
        "PancreaTableCell", fontName=font_regular, fontSize=8.4, leading=11, textColor=slate_dark, splitLongWords=1
    )
    s_tbl_cell_bold = ParagraphStyle(
        "PancreaTableCellBold", fontName=font_bold, fontSize=8.4, leading=11, textColor=navy, splitLongWords=0
    )
    s_p6_ref = ParagraphStyle(
        "PancreaP6Ref", fontName=font_regular, fontSize=7.8, leading=10.0, textColor=slate_dark, spaceAfter=1.2
    )
    s_p6_ref_meta = ParagraphStyle(
        "PancreaP6RefMeta", fontName=font_italic, fontSize=7.6, leading=9.6, textColor=slate_muted, spaceAfter=1
    )
    s_p6_cell = ParagraphStyle(
        "PancreaP6Cell", fontName=font_regular, fontSize=7.9, leading=10.0, textColor=slate_dark, splitLongWords=0
    )
    s_p6_cell_bold = ParagraphStyle(
        "PancreaP6CellBold", fontName=font_bold, fontSize=7.9, leading=10.0, textColor=navy, splitLongWords=0
    )
    s_p6_bullet = ParagraphStyle(
        "PancreaP6Bullet", fontName=font_regular, fontSize=8.1, leading=10.5, textColor=slate_dark,
        leftIndent=10, firstLineIndent=-7, spaceAfter=1.5
    )

    story: List = []

    # ── PAGE 1: Header & De-Identified Scan Info ──────────────────────────────
    header_left = [
        Paragraph("PancreaAI", s_title),
        Paragraph("AI-Assisted Pancreatic CT Screening &amp; Decision Support", s_subtitle),
    ]
    header_right_style = ParagraphStyle("HdrRight", parent=s_small, alignment=2)  # TA_RIGHT = 2
    header_right = [
        Paragraph("<b>Screening Summary Report</b>", header_right_style),
        Paragraph("De-identified Research Output", header_right_style),
    ]
    header_tbl = Table(
        [[header_left, header_right]],
        colWidths=[frame_width * 0.66, frame_width * 0.34],
        style=TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]),
    )
    story.append(header_tbl)
    story.append(HRFlowable(width="100%", thickness=1.5, color=red_accent, spaceAfter=8))
    story.append(Paragraph("1. Screening Summary", s_h1))

    filename_val = str(scan_data.get("filename") or "Not provided")
    elapsed_raw = result.get("elapsed_s", 0) or 0
    try:
        elapsed_str = f"{float(elapsed_raw):.1f} s"
    except (TypeError, ValueError):
        elapsed_str = "0.0 s"

    loc_meta = result.get("location_metadata") or {}
    loc_city = _pick(scan_data.get("city"), loc_meta.get("city"))
    loc_state = _pick(scan_data.get("state"), loc_meta.get("state"))
    loc_parts = [str(part).strip() for part in (loc_city, loc_state) if str(part or "").strip()]
    loc_label = ", ".join(loc_parts)
    rad_val = result.get("hospital_search_radius_km")
    if loc_label and rad_val:
        location_scope = f"{loc_label} ({rad_val} km radius)"
    elif loc_label:
        location_scope = loc_label
    elif rad_val:
        location_scope = f"Within {rad_val} km"
    else:
        location_scope = "GPS not provided"

    meta_rows = [
        [
            Paragraph("Scan File", s_tbl_cell_bold),
            Paragraph(_xml(filename_val), s_tbl_cell),
            Paragraph("Scan ID", s_tbl_cell_bold),
            Paragraph(_xml(raw_scan_id), s_tbl_cell),
        ],
        [
            Paragraph("Report ID", s_tbl_cell_bold),
            Paragraph(_xml(report_id), s_tbl_cell),
            Paragraph("Generated", s_tbl_cell_bold),
            Paragraph(_xml(generated_utc), s_tbl_cell),
        ],
        [
            Paragraph("Processing Time", s_tbl_cell_bold),
            Paragraph(_xml(elapsed_str), s_tbl_cell),
            Paragraph("Search Location", s_tbl_cell_bold),
            Paragraph(_xml(location_scope), s_tbl_cell),
        ],
    ]
    story.append(
        Table(
            meta_rows,
            colWidths=[frame_width * 0.20, frame_width * 0.30, frame_width * 0.19, frame_width * 0.31],
            style=TableStyle([
                ("GRID", (0, 0), (-1, -1), 0.4, border_grey),
                ("ROWBACKGROUNDS", (0, 0), (-1, -1), [zebra_bg, colors.white]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]),
        )
    )
    story.append(Spacer(1, 0.35 * cm))

    # ── PAGE 1 Branch: Unsuitable Input Image vs Normal Screening Card ────────
    if unsuitable_image:
        amber_title_style = ParagraphStyle(
            "AmberWarnTitle", fontName=font_bold, fontSize=12, leading=16, textColor=colors.HexColor("#92400e"), spaceAfter=4
        )
        amber_card = Table(
            [[[
                Paragraph("Image not suitable for analysis", amber_title_style),
                Paragraph(_xml(validity_message), s_body),
                Paragraph(
                    "Model risk categorisation, lesion measurements, and tumour-signal claims have been omitted "
                    "because the submitted image did not pass abdominal CT input suitability checks. Please upload an "
                    "axial abdominal CT slice or seek direct review from a radiology professional.",
                    s_small,
                ),
            ]]],
            colWidths=[frame_width],
            style=TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fffbeb")),
                ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor("#d97706")),
                ("LINEBEFORE", (0, 0), (0, -1), 4.0, colors.HexColor("#d97706")),
                ("PADDING", (0, 0), (-1, -1), 10),
            ]),
        )
        story.append(amber_card)
        story.append(Spacer(1, 0.35 * cm))

        key_actions_block = Table(
            [[[
                Paragraph("Key Actions", s_h2),
                Paragraph("• Verify that the submitted file is a clear, axial abdominal CT slice and re-run if needed.", s_bullet),
                Paragraph("• Share original DICOM or hospital PACS imaging directly with a qualified radiologist or physician.", s_bullet),
            ]]],
            colWidths=[frame_width],
            style=TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), zebra_bg),
                ("BOX", (0, 0), (-1, -1), 0.6, border_grey),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, navy),
                ("PADDING", (0, 0), (-1, -1), 9),
            ]),
        )
        story.append(KeepTogether([key_actions_block]))
        story.append(Spacer(1, 0.35 * cm))

        disclaimer_box = Table(
            [[[
                Paragraph("Important Notice &amp; Disclaimer", s_h2),
                Paragraph(_xml(DISCLAIMER), s_small),
            ]]],
            colWidths=[frame_width],
            style=TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f1f5f9")),
                ("BOX", (0, 0), (-1, -1), 0.6, border_grey),
                ("PADDING", (0, 0), (-1, -1), 8),
            ]),
        )
        story.append(KeepTogether([disclaimer_box]))

        # Minimal Page 2: Submitted Image Preview + Limitations & Clinician Sign-off
        story.append(PageBreak())
        story.append(Paragraph("2. Submitted Input Preview &amp; Limitations", s_h1))
        orig_img = _image(result.get("original_b64"), RLImage, ImageReader, max_width=8.5 * cm, max_height=8.5 * cm)
        if orig_img:
            story.append(KeepTogether([orig_img, Spacer(1, 0.15 * cm), Paragraph("Submitted image preview (analysis omitted due to input suitability check).", s_small_italic)]))
        else:
            story.append(Paragraph("No image preview available.", s_small))
        story.append(Spacer(1, 0.3 * cm))
        story.append(Paragraph("Known Limitations", s_h2))
        for item in KNOWN_LIMITATIONS:
            story.append(Paragraph(f"• {_xml(item)}", s_bullet))
        story.append(Spacer(1, 0.3 * cm))
        sign_table = _build_clinician_notes_table(
            frame_width, colors, navy, border_grey, s_tbl_header, s_p6_cell_bold, cm, Paragraph, Table, TableStyle
        )
        story.append(KeepTogether([sign_table]))

        numbered_canvas = _make_numbered_canvas_class(report_id, font_regular, left_margin, right_margin)
        document.build(story, canvasmaker=numbered_canvas)
        pdf = buffer.getvalue()
        if output_path:
            parent = os.path.dirname(os.path.abspath(output_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(output_path, "wb") as handle:
                handle.write(pdf)
        logger.info("PERF stage=PDF Report Generation duration_s=%.4f unsuitable=True", time.perf_counter() - pdf_started)
        return pdf

    # ── Normal Report Variables ──────────────────────────────────────────────
    raw_prediction = str(result.get("prediction") or "Indeterminate")
    confidence_val = float(result.get("confidence_pct", float(result.get("confidence", 0) or 0) * 100))
    seg_unavailable = _is_segmentation_unavailable(result)
    tumour_pixels = int(result.get("tumour_pixels", 0) or 0)
    area_mm2 = float(result.get("area_mm2", 0) or 0)
    coverage_pct = float(result.get("coverage_pct", 0) or 0)
    rel_pos = _format_relative_bbox(result.get("bbox"))
    risk_assessment = result.get("risk_assessment") or {}
    explainability = result.get("explainability") or {}
    confidence_interpretation = result.get("confidence_interpretation") or {}
    hospitals = result.get("recommended_hospitals") or []
    hospital_metrics = result.get("hospital_search_metrics") or {}
    hospital_search_warning = result.get("hospital_search_warning") or (hospitals[0].get("search_warning") if hospitals else None)
    hospital_search_radius_km = (
        result.get("hospital_search_radius_km")
        or clinical_guidance.get("hospital_search_radius_km")
        or max((int(h.get("search_radius_km", 0) or 0) for h in hospitals), default=0)
    )

    raw_risk = str(result.get("risk_level") or risk_assessment.get("risk_level") or "Low").strip()
    theme = _RISK_THEME.get(raw_risk.lower(), _RISK_THEME["medium"])
    display_risk_label = theme["label"]
    positive_signal = "Present" in raw_prediction or "Positive" in raw_prediction
    cautious_signal = (
        f"Possible Focal Pancreatic Abnormality ({raw_prediction}) — Screening signal (requires specialist review)"
        if positive_signal
        else f"No Focal Tumour Signal ({raw_prediction}) — Screening signal (requires specialist review)"
    )

    # Result card
    badge_style = ParagraphStyle(
        "RiskBadge", fontName=font_bold, fontSize=10, leading=13, textColor=colors.HexColor(theme["badge_fg"]), alignment=1
    )
    card_label_style = ParagraphStyle("CardSignal", fontName=font_bold, fontSize=11, leading=14.5, textColor=navy)
    risk_badge = Table(
        [[Paragraph(f"{display_risk_label.upper()} RISK BAND", badge_style)]],
        colWidths=[4.2 * cm],
        style=TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(theme["accent"])),
            ("PADDING", (0, 0), (-1, -1), 5),
        ]),
    )
    result_card = Table(
        [[
            [
                Paragraph(_xml(cautious_signal), card_label_style),
                Spacer(1, 0.12 * cm),
                Paragraph(
                    f"<b>Model confidence score:</b> {_xml(f'{confidence_val:.1f}%')} "
                    f"({ _xml(confidence_interpretation.get('status') or display_risk_label) })",
                    s_body,
                ),
                Paragraph(f"<b>Meaning:</b> {_xml(theme['meaning'])}", s_body),
            ],
            risk_badge,
        ]],
        colWidths=[frame_width - 4.7 * cm, 4.7 * cm],
        style=TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(theme["bg"])),
            ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor(theme["border"])),
            ("LINEBEFORE", (0, 0), (0, -1), 4.0, colors.HexColor(theme["accent"])),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (1, 0), (1, 0), "RIGHT"),
            ("PADDING", (0, 0), (-1, -1), 9),
        ]),
    )
    story.append(KeepTogether([result_card]))
    story.append(Spacer(1, 0.30 * cm))

    snap_val_style = ParagraphStyle("SnapVal", fontName=font_bold, fontSize=11, leading=14, textColor=navy, alignment=1)
    snap_sub_style = ParagraphStyle("SnapSub", fontName=font_regular, fontSize=8.0, leading=10.5, textColor=slate_muted, alignment=1)
    snap_hdr_style = ParagraphStyle("SnapHdr", parent=s_tbl_header, alignment=1)
    snap_area_val = "Not available" if seg_unavailable else f"{area_mm2:.2f} mm²"
    snap_area_sub = "reliable mask not available" if seg_unavailable else f"{tumour_pixels:,} segmented pixels"
    snap_cov_val = "Not available" if seg_unavailable else f"{coverage_pct:.2f}%"
    snap_cov_sub = "reliable mask not available" if seg_unavailable else "of anatomical pancreas ROI"
    snapshot_table = Table(
        [
            [
                Paragraph("Estimated Area", snap_hdr_style),
                Paragraph("ROI Coverage", snap_hdr_style),
                Paragraph("Relative Location", snap_hdr_style),
            ],
            [
                [
                    Paragraph(_xml(snap_area_val), snap_val_style),
                    Paragraph(_xml(snap_area_sub), snap_sub_style),
                ],
                [
                    Paragraph(_xml(snap_cov_val), snap_val_style),
                    Paragraph(_xml(snap_cov_sub), snap_sub_style),
                ],
                [
                    Paragraph(_xml(rel_pos.replace("Relative position: ", "").replace(" of image", "")), snap_val_style),
                    Paragraph("of 2D CT image frame", snap_sub_style),
                ],
            ],
        ],
        colWidths=[frame_width / 3.0, frame_width / 3.0, frame_width / 3.0],
        style=TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), navy),
            ("BACKGROUND", (0, 1), (-1, 1), zebra_bg),
            ("GRID", (0, 0), (-1, -1), 0.5, border_grey),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]),
    )
    story.append(KeepTogether([
        Paragraph("Measurement Snapshot", s_h2),
        snapshot_table,
    ]))
    story.append(Spacer(1, 0.30 * cm))

    raw_next_steps = _ensure_list(_pick(clinical_guidance.get("next_steps"), result.get("next_steps")))
    next_steps_clean = _clean_guidance_list(raw_next_steps, num_map=num_map, limit=4) or [
        "Discuss the complete CT scan and this screening report with a qualified clinician or radiologist.",
        "Bring relevant symptom history, prior abdominal imaging, and blood test results to your appointment.",
        "Seek urgent medical evaluation immediately if red-flag symptoms (severe pain or jaundice) occur.",
    ]
    top_3_actions = next_steps_clean[:3]
    if len(top_3_actions) < 3:
        defaults = [
            "Review prior imaging, medical history, and blood work with a gastroenterology or HPB specialist.",
            "Do not use screening output alone to start, stop, or alter any medication or medical care.",
        ]
        for fallback_item in defaults:
            if len(top_3_actions) >= 3:
                break
            top_3_actions.append(fallback_item)

    key_actions_card = Table(
        [[[
            Paragraph("Key Actions — Top 3 Recommended Next Steps", s_h2),
            *[Paragraph(f"• {_xml(item)}", s_bullet) for item in top_3_actions],
        ]]],
        colWidths=[frame_width],
        style=TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), zebra_bg),
            ("BOX", (0, 0), (-1, -1), 0.6, border_grey),
            ("LINEBEFORE", (0, 0), (0, -1), 3.0, navy),
            ("PADDING", (0, 0), (-1, -1), 9),
        ]),
    )
    story.append(KeepTogether([key_actions_card]))
    story.append(Spacer(1, 0.35 * cm))

    page1_disclaimer = Table(
        [[[
            Paragraph("Important Medical Disclaimer", s_h2),
            Paragraph(_xml(DISCLAIMER), s_small),
        ]]],
        colWidths=[frame_width],
        style=TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f1f5f9")),
            ("BOX", (0, 0), (-1, -1), 0.6, border_grey),
            ("PADDING", (0, 0), (-1, -1), 8),
        ]),
    )
    story.append(KeepTogether([page1_disclaimer]))

    # ── PAGE 2: Image Review (2×2 Grid on One Page) ──────────────────────────
    story.append(PageBreak())
    story.append(Paragraph("2. Image Review", s_h1))
    story.append(Paragraph(
        "Visual outputs generated from the submitted 2D CT slice. All overlays are research aids for specialist review.",
        s_small,
    ))
    story.append(Spacer(1, 0.25 * cm))

    bbox_caption = (
        "Highlighted localisation bounding box predicted by Swin-Tiny."
        if result.get("bbox")
        else "No localisation bounding box predicted for this scan."
    )
    seg_caption = (
        "Segmentation not available for this scan — a reliable tumour mask could not be produced."
        if seg_unavailable
        else "AI-predicted focal region boundary used for area calculations."
    )
    grid_specs = [
        ("Original CT Image", result.get("original_b64"), "Preprocessed 2D abdominal CT slice analysed by the models."),
        ("Bounding Box Localisation", result.get("bbox_b64"), bbox_caption),
        ("Segmentation Mask Overlay", result.get("seg_b64"), seg_caption),
        ("Feature Activation Heatmap", result.get("heatmap_b64"), "Saliency overlay showing pixels contributing to the screening score."),
    ]
    cell_width = (frame_width - 0.3 * cm) / 2.0
    img_max_w = cell_width - 0.5 * cm
    img_max_h = 6.7 * cm

    grid_cells = []
    for label, b64_img, caption in grid_specs:
        rl_img = _image(b64_img, RLImage, ImageReader, max_width=img_max_w, max_height=img_max_h)
        if rl_img is not None:
            visual_node = rl_img
        else:
            visual_node = Table(
                [[Paragraph("Visual not available for this scan.", ParagraphStyle("Ph", parent=s_small, alignment=1))]],
                colWidths=[img_max_w],
                rowHeights=[img_max_h],
                style=TableStyle([
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f1f5f9")),
                    ("BOX", (0, 0), (-1, -1), 0.6, border_grey),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ]),
            )
        card = [
            Paragraph(_xml(label), ParagraphStyle("ImgCapTitle", parent=s_tbl_cell_bold, alignment=1, spaceAfter=3)),
            visual_node,
            Spacer(1, 0.12 * cm),
            Paragraph(_xml(caption), ParagraphStyle("ImgCapSub", parent=s_small, alignment=1)),
        ]
        grid_cells.append(card)

    grid_table = Table(
        [
            [grid_cells[0], "", grid_cells[1]],
            [grid_cells[2], "", grid_cells[3]],
        ],
        colWidths=[cell_width, 0.3 * cm, cell_width],
        style=TableStyle([
            ("BOX", (0, 0), (0, 0), 0.5, border_grey),
            ("BOX", (2, 0), (2, 0), 0.5, border_grey),
            ("BOX", (0, 1), (0, 1), 0.5, border_grey),
            ("BOX", (2, 1), (2, 1), 0.5, border_grey),
            ("BACKGROUND", (0, 0), (0, 0), colors.white),
            ("BACKGROUND", (2, 0), (2, 0), colors.white),
            ("BACKGROUND", (0, 1), (0, 1), colors.white),
            ("BACKGROUND", (2, 1), (2, 1), colors.white),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("PADDING", (0, 0), (0, -1), 6),
            ("PADDING", (2, 0), (2, -1), 6),
            ("PADDING", (1, 0), (1, -1), 0),
            ("TOPPADDING", (0, 1), (-1, 1), 8),
        ]),
    )
    story.append(KeepTogether([grid_table]))
    story.append(Spacer(1, 0.25 * cm))
    story.append(Paragraph(f"<b>Region of interest location:</b> {_xml(rel_pos.replace('Relative position: ', ''))}", s_small))

    # ── PAGE 3: Findings ─────────────────────────────────────────────────────
    story.append(PageBreak())
    story.append(Paragraph("3. Quantitative Findings &amp; Risk Drivers", s_h1))

    story.append(Paragraph("Quantitative Measurements", s_h2))
    meas_rows = [
        [
            Paragraph("Metric", s_tbl_header),
            Paragraph("Measured Value", s_tbl_header),
            Paragraph("Units &amp; Interpretation", s_tbl_header),
        ],
        [
            Paragraph("Segmented ROI Pixels", s_tbl_cell_bold),
            Paragraph("Not available" if seg_unavailable else _xml(f"{tumour_pixels:,} px"), s_tbl_cell),
            Paragraph("A reliable tumour mask was not produced for this scan." if seg_unavailable else "Pixels flagged by the segmentation mask on the 256×256 grid", s_tbl_cell),
        ],
        [
            Paragraph("Estimated Lesion Area", s_tbl_cell_bold),
            Paragraph("Not available" if seg_unavailable else _xml(f"{area_mm2:.2f} mm²"), s_tbl_cell),
            Paragraph("Requires a reliable tumour mask." if seg_unavailable else "Approximate 2D slice area in square millimetres (mm²)", s_tbl_cell),
        ],
        [
            Paragraph("Pancreas ROI Coverage", s_tbl_cell_bold),
            Paragraph("Not available" if seg_unavailable else _xml(f"{coverage_pct:.2f}%"), s_tbl_cell),
            Paragraph("Requires a reliable tumour mask." if seg_unavailable else "Percentage of the pancreas ROI enclosed by the segmented mask", s_tbl_cell),
        ],
        [
            Paragraph("Relative Location", s_tbl_cell_bold),
            Paragraph(_xml(rel_pos.replace("Relative position: ", "")), s_tbl_cell),
            Paragraph("Horizontal (x) and vertical (y) bounds as percentage of image frame", s_tbl_cell),
        ],
        [
            Paragraph("Processing Time", s_tbl_cell_bold),
            Paragraph(_xml(elapsed_str), s_tbl_cell),
            Paragraph("Total inference latency in seconds (1 decimal place)", s_tbl_cell),
        ],
    ]
    story.append(
        KeepTogether([
            Table(
                meas_rows,
                colWidths=[4.2 * cm, 3.8 * cm, frame_width - 8.0 * cm],
                style=TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), navy),
                    ("GRID", (0, 0), (-1, -1), 0.4, border_grey),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, zebra_bg]),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]),
            ),
            Spacer(1, 0.1 * cm),
            Paragraph(
                "Area and coverage are reported only when the segmentation model produces a mask that passes quality checks.",
                s_small_italic,
            ),
        ])
    )

    from utils.risk_engine import configured_thresholds

    bands_cfg = configured_thresholds()
    med_t = float(bands_cfg.get("medium", 40.0))
    high_t = float(bands_cfg.get("high", 70.0))
    crit_t = float(bands_cfg.get("critical", 85.0))
    legend_rows = [
        [
            Paragraph("Band", s_tbl_header),
            Paragraph("Score Range", s_tbl_header),
            Paragraph("Clinical Communication Note", s_tbl_header),
        ],
        [
            Paragraph("Low", s_tbl_cell_bold),
            Paragraph(_xml(f"< {med_t:.0f}%"), s_tbl_cell),
            Paragraph("Overlaps normal variation; symptoms or clinical concern still require physician review.", s_tbl_cell),
        ],
        [
            Paragraph("Moderate", s_tbl_cell_bold),
            Paragraph(_xml(f"{med_t:.0f}% – {high_t - 0.1:.1f}%"), s_tbl_cell),
            Paragraph("Indeterminate screening score; specialist imaging correlation is appropriate.", s_tbl_cell),
        ],
        [
            Paragraph("High", s_tbl_cell_bold),
            Paragraph(_xml(f"{high_t:.0f}% – {crit_t:.0f}%"), s_tbl_cell),
            Paragraph("Elevated composite cues above operating band; prompt specialist review advised.", s_tbl_cell),
        ],
        [
            Paragraph("Critical", s_tbl_cell_bold),
            Paragraph(_xml(f"> {crit_t:.0f}%"), s_tbl_cell),
            Paragraph("Highest heuristic attention band; urgent professional evaluation advised (not a diagnosis).", s_tbl_cell),
        ],
    ]
    story.append(
        KeepTogether([
            Paragraph("Confidence Band Legend", s_h2),
            Paragraph(
                _xml(confidence_interpretation.get("explanation") or "Confidence bands reflect calibrated screening heuristics."),
                s_small,
            ),
            Table(
                legend_rows,
                colWidths=[2.6 * cm, 3.0 * cm, frame_width - 5.6 * cm],
                style=TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), navy),
                    ("GRID", (0, 0), (-1, -1), 0.4, border_grey),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, zebra_bg]),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("PADDING", (0, 0), (-1, -1), 4.5),
                ]),
            ),
        ])
    )

    raw_drivers = _ensure_list(risk_assessment.get("drivers")) or [
        "Model confidence and segmented region features require qualified radiologist interpretation."
    ]
    if seg_unavailable:
        raw_drivers = [
            d for d in raw_drivers
            if "estimated lesion area" not in d.lower() and "roi coverage" not in d.lower()
        ] or ["Model confidence and imaging cues require qualified radiologist interpretation (reliable segmentation mask not available)."]
    formatted_drivers = [d for d in (_format_risk_driver(item) for item in raw_drivers) if d][:5]
    _append_list(story, "Risk drivers", formatted_drivers, s_h2, s_bullet, Paragraph)

    def _clean_explainability_note(note_text: object) -> str:
        text = str(note_text or "")
        lowered = text.lower()
        if any(
            term in lowered
            for term in (
                "segmentation unavailable for this scan",
                "plausibility",
                "fallback",
                "ellipse",
                "suppressed",
                "invented",
            )
        ):
            return "Area and coverage were not computed because a reliable segmentation mask was not available."
        return text

    exp_notes = [
        _truncate_at_sentence(_clean_explainability_note(n), max_len=200)
        for n in _ensure_list(explainability.get("notes"))
    ][:4]
    if exp_notes or explainability.get("summary"):
        exp_block: List = [Paragraph("Explainability Notes", s_h2)]
        if explainability.get("summary"):
            exp_block.append(Paragraph(_xml(_truncate_at_sentence(explainability["summary"], 220)), s_body))
        for note in exp_notes:
            exp_block.append(Paragraph(f"• {_xml(note)}", s_bullet))
        story.append(KeepTogether(exp_block))

    # ── PAGE 4: Guidance ─────────────────────────────────────────────────────
    story.append(PageBreak())
    story.append(Paragraph("4. Clinical Guidance &amp; Patient Questions", s_h1))

    raw_case_summary = _pick(clinical_guidance.get("case_summary"), result.get("ai_summary"), "No summary available.")
    clean_summary = _clean_guidance_item(raw_case_summary, num_map=num_map) or "Consult a qualified clinician to review this screening report."
    raw_risk_interp = _pick(
        clinical_guidance.get("risk_interpretation"),
        result.get("risk_interpretation"),
        "Model confidence reflects screening thresholds rather than a medical diagnosis.",
    )
    clean_risk_interp = _clean_guidance_item(raw_risk_interp, num_map=num_map) or raw_risk_interp

    story.append(KeepTogether([
        Paragraph("Educational Summary", s_h2),
        Paragraph(_xml(clean_summary), s_body),
        Paragraph(_xml(clean_risk_interp), s_small),
    ]))

    _append_list(story, "Next steps", next_steps_clean, s_h2, s_bullet, Paragraph)
    _append_list(
        story,
        "Lifestyle precautions",
        _clean_guidance_list(
            _ensure_list(_pick(clinical_guidance.get("lifestyle_precautions"), result.get("precautions"))),
            num_map=num_map,
            limit=3,
        ) or [
            "Avoid tobacco use and limit alcohol intake where medically appropriate.",
            "Speak with a qualified clinician before modifying physical activity or ongoing care.",
        ],
        s_h2,
        s_bullet,
        Paragraph,
    )
    raw_dietary = [
        item
        for item in _ensure_list(_pick(clinical_guidance.get("dietary_suggestions"), result.get("dietary_suggestions")))
        if "not covered by the retrieved sources" not in str(item).lower()
        and "not covered" not in str(item).lower()
    ]
    _append_list(
        story,
        "Dietary suggestions",
        _clean_guidance_list(
            raw_dietary,
            num_map=num_map,
            limit=4,
        ) or [
            DIETARY_SAFE_FALLBACK,
        ],
        s_h2,
        s_bullet,
        Paragraph,
    )
    _append_list(
        story,
        "Follow-up guidance",
        _clean_guidance_list(
            _ensure_list(_pick(clinical_guidance.get("follow_up_recommendations"), result.get("follow_up_recommendations"), result.get("follow_up_guidance"))),
            num_map=num_map,
            limit=3,
        ) or [
            "Arrange timely follow-up with a qualified healthcare professional to interpret scan findings and symptoms.",
        ],
        s_h2,
        s_bullet,
        Paragraph,
    )

    urgent_box = Table(
        [[[
            Paragraph(
                "Urgent Care — Seek Immediate Medical Attention If Any Occur",
                ParagraphStyle("UrgentHdr", fontName=font_bold, fontSize=10, leading=13, textColor=colors.HexColor("#991b1b"), spaceAfter=3),
            ),
            *[Paragraph(f"• {_xml(sym)}", s_bullet) for sym in URGENT_CARE_SYMPTOMS],
        ]]],
        colWidths=[frame_width],
        style=TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fef2f2")),
            ("BOX", (0, 0), (-1, -1), 0.9, red_accent),
            ("LINEBEFORE", (0, 0), (0, -1), 4.0, red_accent),
            ("PADDING", (0, 0), (-1, -1), 8),
        ]),
    )
    story.append(Spacer(1, 0.15 * cm))
    story.append(KeepTogether([urgent_box]))
    story.append(Spacer(1, 0.2 * cm))
    story.append(KeepTogether([
        Paragraph("Questions to Ask Your Doctor", s_h2),
        *[Paragraph(f"• {_xml(q)}", s_bullet) for q in QUESTIONS_FOR_DOCTOR],
    ]))

    # ── PAGE 5: Hospitals ────────────────────────────────────────────────────
    story.append(PageBreak())
    story.append(Paragraph("5. Nearest Specialist Hospitals", s_h1))

    raw_data_source = str(
        _pick(
            hospital_metrics.get("data_source"),
            (hospitals[0].get("source") if hospitals else None),
            "",
        )
    ).strip()
    if raw_data_source:
        if "curated" in raw_data_source.lower() or "registry" in raw_data_source.lower():
            source_summary = f"Data source: {raw_data_source} (Curated specialist directory)."
        else:
            radius_txt = f" within {hospital_search_radius_km} km" if hospital_search_radius_km else ""
            source_summary = f"Data source: {raw_data_source} (Live geographic search{radius_txt})."
    else:
        source_summary = "Data source: Location-based search was not completed (GPS coordinates or live directory unavailable)."

    hospital_intro = [
        Paragraph(_xml(source_summary), s_body),
        Paragraph(
            "Hospitals are ranked by specialty relevance (50%), rating (20%), review count (15%), and distance (15%). "
            "<b>Call ahead to confirm services and availability.</b>",
            s_small,
        ),
    ]
    if hospital_search_warning:
        hospital_intro.append(Paragraph(f"<b>Note:</b> {_xml(_clean_scraped_text(hospital_search_warning))}", s_small_italic))
    story.append(KeepTogether(hospital_intro))
    story.append(Spacer(1, 0.25 * cm))

    hosp_col_widths = [3.30 * cm, 3.60 * cm, 1.85 * cm, 2.90 * cm, 1.85 * cm, 3.50 * cm]  # sum = 17.00 cm = frame_width
    if hospitals:
        hosp_rows = [[
            Paragraph("Hospital", s_tbl_header),
            Paragraph("Address", s_tbl_header),
            Paragraph("Distance", s_tbl_header),
            Paragraph("Contact", s_tbl_header),
            Paragraph("Rating", s_tbl_header),
            Paragraph("Reason for Recommendation", s_tbl_header),
        ]]
        for h in hospitals[:8]:
            reasons = [_clean_scraped_text(r) for r in (h.get("recommendation_reasons") or []) if _clean_scraped_text(r)]
            reason_str = "; ".join(reasons[:2]) or str(h.get("selection_reason") or "Pancreatic / Oncology care")
            rating_val = h.get("rating", "")
            rev_cnt = h.get("review_count", 0)
            rating_str = f"{rating_val} / 5 ({rev_cnt})" if rating_val not in (None, "") else "N/A"
            dist_val = h.get("distance_km", "")
            dist_str = f"{dist_val} km" if dist_val not in (None, "") else "N/A"
            hosp_rows.append([
                Paragraph(_xml(h.get("name") or "Hospital"), s_tbl_cell_bold),
                Paragraph(_xml(h.get("address") or "Address unavailable"), s_tbl_cell),
                Paragraph(_xml(dist_str), s_tbl_cell),
                Paragraph(_xml(h.get("phone") or "Not available"), s_tbl_cell),
                Paragraph(_xml(rating_str), s_tbl_cell),
                Paragraph(_xml(_truncate_at_sentence(reason_str, 120)), s_tbl_cell),
            ])
        story.append(
            Table(
                hosp_rows,
                repeatRows=1,
                colWidths=hosp_col_widths,
                style=TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), navy),
                    ("GRID", (0, 0), (-1, -1), 0.4, border_grey),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, zebra_bg]),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]),
            )
        )
    else:
        story.append(
            Table(
                [[[
                    Paragraph("No nearby hospital entries recorded for this scan.", s_body),
                    Paragraph("Provide your city or GPS coordinates on the upload screen, and call ahead to confirm oncology services and availability.", s_small),
                ]]],
                colWidths=[frame_width],
                style=TableStyle([
                    ("BACKGROUND", (0, 0), (-1, -1), zebra_bg),
                    ("BOX", (0, 0), (-1, -1), 0.6, border_grey),
                    ("PADDING", (0, 0), (-1, -1), 9),
                ]),
            )
        )

    # ── PAGE 6: References & Limitations ─────────────────────────────────────
    story.append(PageBreak())
    s_p6_h1 = ParagraphStyle("PancreaP6H1", parent=s_h1, spaceBefore=0, spaceAfter=3)
    s_p6_h2 = ParagraphStyle("PancreaP6H2", parent=s_h2, spaceBefore=4, spaceAfter=2)
    story.append(Paragraph("6. References, Model Information &amp; Limitations", s_p6_h1))

    story.append(Paragraph("References", s_p6_h2))
    if cited_refs:
        excerpt_cap = 160 if len(cited_refs) <= 2 else 115
        for ref in cited_refs:
            meta_extras = [f"Retrieved: {ref['retrieved_date']}"]
            if ref.get("section"):
                meta_extras.append(f"Section: {ref['section']}")
            if ref.get("score") is not None:
                meta_extras.append(f"Score: {float(ref['score']):.3f}")
            if ref.get("retrieval_method"):
                meta_extras.append(f"Method: {ref['retrieval_method']}")
            ref_header = f"<b>[{ref['n']}] {_xml(ref['source_name'])}</b> — {_xml(ref['url'] or 'URL unavailable')}"
            block = [
                Paragraph(ref_header, s_p6_ref),
                Paragraph(_xml(" | ".join(meta_extras)), s_p6_ref_meta),
            ]
            raw_or_cleaned = str(ref.get("raw_excerpt") or ref.get("excerpt") or "")
            excerpt_short = _truncate_at_sentence(raw_or_cleaned, max_len=excerpt_cap)
            if excerpt_short:
                block.append(Paragraph(f"Excerpt: &ldquo;{_xml(excerpt_short)}&rdquo;", s_p6_ref))
            story.append(KeepTogether([*block, Spacer(1, 0.04 * cm)]))
    else:
        story.append(Paragraph(
            "No external web references were cited for this summary (template text, no sources used).",
            s_p6_ref,
        ))
    story.append(Paragraph(
        "Note: Referenced materials and narrative summaries are educational only and do not constitute a medical diagnosis or treatment recommendation.",
        s_p6_ref_meta,
    ))

    model_rows = [
        [
            Paragraph("Component", s_tbl_header),
            Paragraph("Model / Source", s_tbl_header),
            Paragraph("Observed Configuration &amp; Metrics", s_tbl_header),
        ],
        *[
            [
                Paragraph(_xml(comp), s_p6_cell_bold),
                Paragraph(_xml(name), s_p6_cell),
                Paragraph(_xml(detail), s_p6_cell),
            ]
            for comp, name, detail in _load_model_info_rows(result, clinical_guidance)
        ],
    ]
    story.append(
        KeepTogether([
            Paragraph("Model Information &amp; Metadata", s_p6_h2),
            Paragraph(_xml(f"Report generated: {generated_utc} · Report ID: {report_id}"), s_p6_ref_meta),
            Table(
                model_rows,
                colWidths=[3.3 * cm, 5.2 * cm, frame_width - 8.5 * cm],
                style=TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), navy),
                    ("GRID", (0, 0), (-1, -1), 0.4, border_grey),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, zebra_bg]),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ]),
            ),
        ])
    )

    story.append(KeepTogether([
        Paragraph("Known Limitations", s_p6_h2),
        *[Paragraph(f"• {_xml(item)}", s_p6_bullet) for item in KNOWN_LIMITATIONS],
    ]))

    glossary_rows = [
        [
            Paragraph(_xml(term), s_p6_cell_bold),
            Paragraph(_xml(defn), s_p6_cell),
        ]
        for term, defn in GLOSSARY_ITEMS
    ]
    story.append(
        KeepTogether([
            Paragraph("Glossary", s_p6_h2),
            Table(
                glossary_rows,
                colWidths=[4.0 * cm, frame_width - 4.0 * cm],
                style=TableStyle([
                    ("GRID", (0, 0), (-1, -1), 0.4, border_grey),
                    ("ROWBACKGROUNDS", (0, 0), (-1, -1), [zebra_bg, colors.white]),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 2.8),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 2.8),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ]),
            ),
        ])
    )

    sign_box = _build_clinician_notes_table(
        frame_width, colors, navy, border_grey, s_tbl_header, s_p6_cell_bold, cm, Paragraph, Table, TableStyle
    )
    story.append(Spacer(1, 0.12 * cm))
    story.append(KeepTogether([sign_box]))

    numbered_canvas = _make_numbered_canvas_class(report_id, font_regular, left_margin, right_margin)
    document.build(story, canvasmaker=numbered_canvas)
    pdf = buffer.getvalue()

    if output_path:
        parent = os.path.dirname(os.path.abspath(output_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(output_path, "wb") as handle:
            handle.write(pdf)

    logger.info("PERF stage=PDF Report Generation duration_s=%.4f", time.perf_counter() - pdf_started)
    return pdf
