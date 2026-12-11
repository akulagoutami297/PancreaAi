"""Tests for the multi-page PancreaAI PDF report generator."""

from __future__ import annotations

import base64
import io
import os
import re
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from utils import pdf_report
from utils.pdf_report import _build_cited_references, _clean_scraped_text, _truncate_at_sentence, generate_pdf_report


def _sample_b64_png(color: str = "#334155") -> str:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (256, 256), color)
    draw = ImageDraw.Draw(img)
    draw.rectangle([80, 95, 165, 160], outline="#E63946", width=4)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _full_sample_inputs() -> tuple[dict, dict]:
    b64 = _sample_b64_png()
    scan_data = {
        "id": 42,
        "filename": "ct_pancreas_slice_042.png",
        "city": "Hyderabad",
        "state": "Telangana",
    }
    long_chunk_1 = (
        "Pancreatic cancer may not cause symptoms at first, or they might be hard to spot. "
        "Symptoms include yellowing of the whites of your eyes or skin (jaundice), loss of appetite, "
        "and pain at the top part of your tummy . NHS 111 . NHS 111 . Seek timely evaluation."
    )
    long_chunk_2 = (
        "Risk factors for pancreatic cancer include smoking, obesity, long-standing diabetes, "
        "and chronic pancreatitis. Keeping a healthy weight and avoiding tobacco lowers risk."
    )
    result = {
        "prediction": "Tumour Present",
        "confidence": 0.908,
        "confidence_pct": 90.8,
        "risk_level": "Critical",
        "tumour_pixels": 412,
        "area_mm2": 201.88,
        "coverage_pct": 4.85,
        "bbox": [0.32, 0.40, 0.52, 0.56],
        "elapsed_s": 3.2843,
        "original_b64": b64,
        "bbox_b64": b64,
        "seg_b64": b64,
        "heatmap_b64": b64,
        "ai_summary": (
            'The screening pipeline reported Tumour Present with 90.8% model confidence. '
            'Relevant educational excerpts from retrieved official sources note: '
            f'"{long_chunk_1}" [1]; "{long_chunk_2}" [2]'
        ),
        "llm_provider": "offline-safe-fallback",
        "hospital_search_radius_km": 50,
        "hospital_search_metrics": {
            "search_time_s": 1.42,
            "number_found": 8,
            "number_returned": 3,
            "data_source": "OpenStreetMap Overpass",
        },
        "risk_assessment": {
            "risk_level": "Critical",
            "composite_score": 98.0,
            "explanation": "Composite screening cues are in the highest configured band & require prompt specialist review.",
            "drivers": [
                "Model confidence contributes 90.8 points.",
                "Estimated lesion area 201.9 mm² increased the composite score.",
                "ROI coverage 4.85% increased the composite score.",
                "Lesion contrast 2.15 supported a higher band.",
                "Intensity heterogeneity 0.285 supported a higher band.",
            ],
        },
        "confidence_interpretation": {
            "status": "Strong Evidence",
            "explanation": "The score is in the highest configured band. Treat this as a screening signal only, not a diagnosis.",
            "recommendation": "Seek prompt specialist review.",
        },
        "explainability": {
            "summary": "The pipeline labelled this scan with multiple elevated ROI cues.",
            "notes": [
                "Bright-pixel concentration inside the ROI is 7.2%, treated as a focal hyperdense cue.",
                "Lesion-to-background contrast is 2.15, indicating a distinct local intensity difference.",
            ],
        },
        "rag_sources": [
            {
                "chunk_id": "nhs-1",
                "source_name": "NHS — Symptoms of Pancreatic Cancer",
                "url": "https://www.nhs.uk/conditions/pancreatic-cancer/symptoms/",
                "section": "Main symptoms",
                "score": 0.7124,
                "retrieval_method": "faiss",
                "retrieved_date": "2026-12-01",
                "text": long_chunk_1,
            },
            {
                "chunk_id": "nhs-2",
                "source_name": "NHS — Symptoms of Pancreatic Cancer",
                "url": "https://www.nhs.uk/conditions/pancreatic-cancer/symptoms/",
                "section": "When to get urgent help",
                "score": 0.6841,
                "retrieval_method": "faiss",
                "retrieved_date": "2026-12-01",
                "text": long_chunk_1,
            },
            {
                "chunk_id": "nci-1",
                "source_name": "NCI — Pancreatic Cancer Risk Factors",
                "url": "https://www.cancer.gov/types/pancreatic/causes-risk-factors",
                "section": "Risk factors",
                "score": 0.6512,
                "retrieval_method": "faiss",
                "retrieved_date": "2026-12-01",
                "text": long_chunk_2,
            },
        ],
        "clinical_guidance": {
            "case_summary": (
                "The screening pipeline detected a focal signal <requires correlation & follow-up> [1]. "
                "Prompt review with an HPB specialist is advised [3]."
            ),
            "risk_interpretation": "High score band reflects screening heuristics only.",
            "next_steps": [
                f'Referenced guidance [1] (NHS — Symptoms of Pancreatic Cancer): "{long_chunk_1}"',
                "Bring prior scans & laboratory results to a hepatopancreatobiliary clinic [3].",
            ],
            "lifestyle_precautions": [
                f'Educational lifestyle/risk context [3]: "{long_chunk_2}"',
                "Avoid smoking & excess alcohol pending specialist review [3].",
            ],
            "dietary_suggestions": [
                "Maintain balanced nutrition & hydration under clinical guidance [3].",
            ],
            "follow_up_recommendations": [
                f'From retrieved sources [1]: "{long_chunk_1}"',
            ],
            "citations": [
                {
                    "n": 1,
                    "source_name": "NHS — Symptoms of Pancreatic Cancer",
                    "url": "https://www.nhs.uk/conditions/pancreatic-cancer/symptoms/",
                    "retrieved_date": "2026-12-01",
                },
                {
                    "n": 2,
                    "source_name": "NHS — Symptoms of Pancreatic Cancer",
                    "url": "https://www.nhs.uk/conditions/pancreatic-cancer/symptoms/",
                    "retrieved_date": "2026-12-01",
                },
                {
                    "n": 3,
                    "source_name": "NCI — Pancreatic Cancer Risk Factors",
                    "url": "https://www.cancer.gov/types/pancreatic/causes-risk-factors",
                    "retrieved_date": "2026-12-01",
                },
            ],
            "grounding_status": "grounded-fallback",
            "provider": "offline-safe-fallback",
        },
        "recommended_hospitals": [
            {
                "name": "Asian Institute of Gastroenterology & Oncology",
                "address": "Mindspace Road, Gachibowli, Hyderabad, Telangana",
                "distance_km": 4.8,
                "phone": "+91-40-4244-4222",
                "rating": 4.7,
                "review_count": 1240,
                "source": "OpenStreetMap Overpass",
                "recommendation_reasons": ["Dedicated Gastroenterology & HPB Surgery unit", "Nearby 4.8 km"],
            },
            {
                "name": "Basavatarakam Indo American Cancer Hospital",
                "address": "Road No 10, Banjara Hills, Hyderabad, Telangana",
                "distance_km": 9.3,
                "phone": "+91-40-2355-1235",
                "rating": 4.6,
                "review_count": 980,
                "source": "OpenStreetMap Overpass",
                "recommendation_reasons": ["Tertiary Cancer Institute", "Surgical Oncology"],
            },
        ],
    }
    return scan_data, result


class PDFReportTests(unittest.TestCase):
    def test_full_minimal_and_unsuitable_pdfs_generate_and_stay_within_6_pages(self):
        scan_data, full_result = _full_sample_inputs()
        full_pdf = generate_pdf_report(scan_data, full_result)
        self.assertTrue(full_pdf.startswith(b"%PDF"))

        page_count = len(re.findall(rb"/Type\s*/Page\b", full_pdf))
        self.assertGreaterEqual(page_count, 5)
        self.assertLessEqual(page_count, 6)

        minimal_pdf = generate_pdf_report({}, {})
        self.assertTrue(minimal_pdf.startswith(b"%PDF"))

        unsuitable_result = dict(full_result)
        unsuitable_result["image_validity"] = {
            "is_abdominal_ct": False,
            "message": "Input appears to be a chest radiograph rather than an axial abdominal CT.",
        }
        unsuitable_pdf = generate_pdf_report(scan_data, unsuitable_result)
        self.assertTrue(unsuitable_pdf.startswith(b"%PDF"))
        unsuitable_pages = len(re.findall(rb"/Type\s*/Page\b", unsuitable_pdf))
        self.assertLessEqual(unsuitable_pages, 2)

    def test_hospital_table_has_white_header_text_and_fits_frame_width(self):
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.units import cm
        from reportlab.platypus import Paragraph, Table

        captured_tables = []

        class CapturingTable(Table):
            def __init__(self, data, *args, **kwargs):
                self._raw_data = data
                super().__init__(data, *args, **kwargs)
                captured_tables.append(self)

        scan_data, full_result = _full_sample_inputs()
        frame_width = A4[0] - 4.0 * cm

        with patch("reportlab.platypus.Table", CapturingTable):
            pdf = generate_pdf_report(scan_data, full_result)
        self.assertTrue(pdf.startswith(b"%PDF"))

        hospital_tables = [
            tbl for tbl in captured_tables
            if tbl._raw_data
            and isinstance(tbl._raw_data[0][0], Paragraph)
            and tbl._raw_data[0][0].text == "Hospital"
        ]
        self.assertEqual(len(hospital_tables), 1)
        hosp_table = hospital_tables[0]

        header_para = hosp_table._raw_data[0][0]
        self.assertEqual(header_para.style.textColor, colors.white)
        self.assertLessEqual(sum(hosp_table._colWidths), frame_width + 1e-6)

    def test_references_are_deduplicated_by_url_and_cleaned(self):
        _, full_result = _full_sample_inputs()
        refs = _build_cited_references(
            full_result,
            full_result["clinical_guidance"],
            full_result["rag_sources"],
        )
        urls = [ref["url"] for ref in refs]
        self.assertEqual(len(urls), len(set(urls)))
        self.assertEqual(len(refs), 2)
        self.assertEqual([r["n"] for r in refs], [1, 2])

        cleaned = _clean_scraped_text("Pain in tummy . NHS 111 . NHS 111 . Follow up.")
        self.assertNotIn(" .", cleaned)
        self.assertEqual(cleaned.count("NHS 111"), 1)

        truncated = _truncate_at_sentence(
            "First full sentence stays intact. Second full sentence ends cleanly. Third partial tail should cut safely here.",
            max_len=85,
        )
        self.assertTrue(truncated.endswith("..."))
        self.assertIn("First full sentence stays intact.", truncated)
        self.assertNotIn("partial", truncated)

    def test_missing_or_corrupt_base64_images_do_not_raise(self):
        scan_data, full_result = _full_sample_inputs()
        broken = dict(full_result)
        broken.update({
            "original_b64": "not-valid-base64!!!",
            "bbox_b64": None,
            "seg_b64": "",
            "heatmap_b64": base64.b64encode(b"not-an-image").decode("ascii"),
        })
        pdf = generate_pdf_report(scan_data, broken)
        self.assertTrue(pdf.startswith(b"%PDF"))

    def test_no_personal_or_patient_fields_in_generated_pdf(self):
        from reportlab.platypus import Paragraph

        captured_texts = []
        orig_para = Paragraph

        class CapturingParagraph(orig_para):
            def __init__(self, text, *args, **kwargs):
                captured_texts.append(str(text))
                super().__init__(text, *args, **kwargs)

        scan_data, full_result = _full_sample_inputs()
        scan_with_pii = dict(scan_data)
        scan_with_pii.update({
            "patient_name": "Dummy Hidden Name",
            "patient_id": "PID-999",
            "age": 67,
            "sex": "Female",
            "referring_clinician": "Dr. Secret Name",
        })

        with patch("reportlab.platypus.Paragraph", CapturingParagraph):
            pdf = generate_pdf_report(scan_with_pii, full_result)
        self.assertTrue(pdf.startswith(b"%PDF"))

        joined = "\n".join(captured_texts)
        for forbidden in (
            "Patient Name",
            "Referring Clinician",
            "Reviewing Clinician",
            "Dummy Hidden Name",
            "PID-999",
            "Dr. Secret Name",
        ):
            self.assertNotIn(forbidden, joined)
        self.assertIsNone(re.search(r"\bAge\b", joined))
        self.assertIsNone(re.search(r"\bSex\b", joined))

        for expected in (
            "Scan File",
            "Scan ID",
            "Report ID",
            "Generated",
            "Processing Time",
            "Search Location",
            "Measurement Snapshot",
            "Estimated Area",
            "ROI Coverage",
            "Clinician notes:",
            "Date:",
        ):
            self.assertIn(expected, joined)

        self.assertIn(b"/Title (PancreaAI Screening Report)", pdf)
        self.assertIn(b"/Author (PancreaAI)", pdf)

    def test_merged_sections_provider_reason_and_segmentation_unavailable_in_pdf(self):
        from reportlab.platypus import Paragraph

        captured_texts = []
        orig_para = Paragraph

        class CapturingParagraph(orig_para):
            def __init__(self, text, *args, **kwargs):
                captured_texts.append(str(text))
                super().__init__(text, *args, **kwargs)

        scan_data, full_result = _full_sample_inputs()
        refs = _build_cited_references(
            full_result,
            full_result["clinical_guidance"],
            full_result["rag_sources"],
        )
        self.assertEqual(len(refs), 2)
        self.assertEqual(refs[0]["section"], "Main symptoms; When to get urgent help")

        fallback_result = dict(full_result)
        fallback_result.update({
            "tumour_pixels": 447,
            "area_mm2": 219.03,
            "coverage_pct": 3.03,
            "llm_provider": "offline-safe-fallback",
            "llm_fallback_reason": "ConnectError: timeout",
            "clinical_guidance": {
                **full_result["clinical_guidance"],
                "provider": "offline-safe-fallback",
                "fallback_reason": "ConnectError: timeout",
            },
        })
        with patch("reportlab.platypus.Paragraph", CapturingParagraph):
            pdf = generate_pdf_report(scan_data, fallback_result)
        self.assertTrue(pdf.startswith(b"%PDF"))
        joined = "\n".join(captured_texts)
        self.assertIn("Not available", joined)
        self.assertNotIn("Segmentation unavailable", joined)
        self.assertNotIn("219.03 mm²", joined)
        self.assertIn("Note: ConnectError: timeout", joined)

        zero_seg_result = dict(full_result)
        zero_seg_result.update({
            "tumour_pixels": 0,
            "area_mm2": 0.0,
            "coverage_pct": 0.0,
            "segmentation_available": False,
            "bbox": None,
        })
        captured_zero = []

        class CapturingZeroPara(orig_para):
            def __init__(self, text, *args, **kwargs):
                captured_zero.append(str(text))
                super().__init__(text, *args, **kwargs)

        with patch("reportlab.platypus.Paragraph", CapturingZeroPara):
            pdf_zero = generate_pdf_report(scan_data, zero_seg_result)
        self.assertTrue(pdf_zero.startswith(b"%PDF"))
        joined_zero = "\n".join(captured_zero)
        self.assertIn("Not available", joined_zero)
        self.assertNotIn("Segmentation unavailable", joined_zero)

    def test_pdf_dietary_section_renders_references_and_never_prints_not_covered(self):
        import html as _html
        from reportlab.platypus import Paragraph

        scan_data, full_result = _full_sample_inputs()
        diet_source = {
            "chunk_id": "diet-pcuk-1",
            "source_name": "Pancreatic Cancer UK — Diet and Pancreatic Cancer",
            "url": "https://www.pancreaticcancer.org.uk/information-and-support/managing-symptoms-and-side-effects/diet-and-pancreatic-cancer/",
            "section": "Key facts",
            "score": 0.6267,
            "retrieval_method": "faiss",
            "retrieved_date": "2026-12-04",
            "text": "Pancreatic enzymes help digest food; discuss dietary needs with a dietitian.",
        }
        grounded_result = dict(full_result)
        grounded_result["rag_sources"] = [*full_result["rag_sources"], diet_source]
        grounded_result["clinical_guidance"] = {
            **full_result["clinical_guidance"],
            "dietary_suggestions": [
                "Balanced nutrition supports energy during evaluation [4].",
                "Discuss personalised nutritional needs with your doctor or registered dietitian [4].",
            ],
            "citations": [
                *full_result["clinical_guidance"]["citations"],
                {
                    "n": 4,
                    "source_name": diet_source["source_name"],
                    "url": diet_source["url"],
                    "retrieved_date": "2026-12-04",
                },
            ],
        }
        refs = _build_cited_references(grounded_result, grounded_result["clinical_guidance"], grounded_result["rag_sources"])
        self.assertEqual([r["n"] for r in refs], [1, 2, 3])
        self.assertEqual(refs[2]["url"], diet_source["url"])

        captured_grounded = []
        orig_para = Paragraph

        class CapturingGroundedPara(orig_para):
            def __init__(self, text, *args, **kwargs):
                captured_grounded.append(str(text))
                super().__init__(text, *args, **kwargs)

        with patch("reportlab.platypus.Paragraph", CapturingGroundedPara):
            pdf_grounded = generate_pdf_report(scan_data, grounded_result)
        self.assertTrue(pdf_grounded.startswith(b"%PDF"))
        joined_grounded = "\n".join(captured_grounded)
        self.assertIn("Dietary suggestions", joined_grounded)
        self.assertIn("Pancreatic Cancer UK — Diet and Pancreatic Cancer", joined_grounded)
        self.assertNotIn("not covered by the retrieved sources", joined_grounded.lower())

        # Legacy 'not covered' strings must be stripped cleanly in favour of safe fallback
        stale_result = dict(full_result)
        stale_result["clinical_guidance"] = {
            **full_result["clinical_guidance"],
            "dietary_suggestions": ["Not covered by the retrieved sources."],
        }
        captured_stale = []

        class CapturingStalePara(orig_para):
            def __init__(self, text, *args, **kwargs):
                captured_stale.append(str(text))
                super().__init__(text, *args, **kwargs)

        with patch("reportlab.platypus.Paragraph", CapturingStalePara):
            pdf_stale = generate_pdf_report(scan_data, stale_result)
        self.assertTrue(pdf_stale.startswith(b"%PDF"))
        joined_stale = _html.unescape("\n".join(captured_stale))
        self.assertIn("Dietary suggestions", joined_stale)
        self.assertIn(pdf_report.DIETARY_SAFE_FALLBACK, joined_stale)
        self.assertNotIn("not covered", joined_stale.lower())

    def test_pdf_contains_no_developer_wording_and_shows_clean_unavailable_copy(self):
        import html as _html
        from reportlab.platypus import Paragraph
        from utils.explainability import explain_prediction

        scan_data, full_result = _full_sample_inputs()
        banned_terms = ("ellipse", "invented", "fallback", "suppressed", "plausibility")

        unavailable_result = dict(full_result)
        unavailable_result.update({
            "segmentation_available": False,
            "segmentation_reason": "model_unavailable",
            "tumour_pixels": 0,
            "area_mm2": 0.0,
            "coverage_pct": 0.0,
            "risk_drivers": [],
            "llm_provider": "offline-safe-fallback",
            "grounding_status": "grounded-fallback",
            "llm_fallback_reason": "ConnectError: timeout",
            "clinical_guidance": {
                **full_result["clinical_guidance"],
                "provider": "offline-safe-fallback",
                "grounding_status": "grounded-fallback",
                "fallback_reason": "ConnectError: timeout",
            },
            "hospital_search_metrics": {
                **full_result.get("hospital_search_metrics", {}),
                "data_source": "curated_registry",
            },
        })
        expl = explain_prediction(unavailable_result)
        unavailable_result["explainability"] = expl
        self.assertTrue(any(
            "Area and coverage were not computed because a reliable segmentation mask was not available." in n
            for n in expl["notes"]
        ))

        unsuitable_result = dict(unavailable_result)
        unsuitable_result.update({
            "image_suitable": False,
            "validity_status": "invalid_input",
            "validity_message": "Submitted image does not appear to be an axial abdominal CT slice.",
        })

        stale_note_result = dict(unavailable_result)
        stale_note_result["explainability"] = {
            **expl,
            "notes": [
                *expl["notes"][:-1],
                "Segmentation unavailable for this scan (mask unavailable, negative prediction, or failed plausibility checks); area and coverage metrics are omitted.",
            ],
        }

        orig_para = Paragraph
        import sys as _sys

        for label, case_result in (
            ("grounded", full_result),
            ("unavailable", unavailable_result),
            ("stale_note", stale_note_result),
            ("unsuitable", unsuitable_result),
        ):
            captured = []

            class CapturingPara(orig_para):
                def __init__(self, text, *args, **kwargs):
                    captured.append(str(text))
                    super().__init__(text, *args, **kwargs)

            with patch("reportlab.platypus.Paragraph", CapturingPara):
                pdf = generate_pdf_report(scan_data, case_result)
            self.assertTrue(pdf.startswith(b"%PDF"), msg=label)
            joined = _html.unescape("\n".join(captured))
            lowered = joined.lower()

            for term in banned_terms:
                self.assertNotIn(term, lowered, msg=f"Found banned term '{term}' in {label} PDF")
            self.assertNotIn("segmentation unavailable", lowered, msg=f"Found 'Segmentation unavailable' in {label} PDF")

            if label == "unavailable":
                self.assertIn("Not available", joined)
                self.assertIn("reliable mask not available", joined)
                self.assertIn(
                    "Segmentation not available for this scan — a reliable tumour mask could not be produced.",
                    joined,
                )
                self.assertIn("A reliable tumour mask was not produced for this scan.", joined)
                self.assertIn("Requires a reliable tumour mask.", joined)
                self.assertIn(
                    "Area and coverage are reported only when the segmentation model produces a mask that passes quality checks.",
                    joined,
                )

            with patch.dict(_sys.modules, {"reportlab": None, "reportlab.lib": None}):
                minimal_pdf = generate_pdf_report(scan_data, case_result).decode("latin-1", errors="ignore").lower()
            for term in banned_terms:
                self.assertNotIn(term, minimal_pdf, msg=f"Found banned term '{term}' in minimal {label} PDF")
            self.assertNotIn("segmentation unavailable", minimal_pdf)


if __name__ == "__main__":
    unittest.main()
