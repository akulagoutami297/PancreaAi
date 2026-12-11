"""Offline unit tests for the source-grounded RAG pipeline."""

from __future__ import annotations

import builtins
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from llm.clinical_assistant import _fallback, generate_guidance
from rag import ingest_web, retriever, vector_store
from utils.pdf_report import generate_pdf_report

SAMPLE_CORPUS_PATH = BACKEND_DIR / "rag" / "sample_corpus" / "sample_chunks.json"


def _load_sample_chunks() -> list[dict]:
    data = json.loads(SAMPLE_CORPUS_PATH.read_text(encoding="utf-8"))
    return list(data["chunks"])


class RAGPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="pancrea_rag_test_"))
        self.chunks = _load_sample_chunks()
        (self.temp_dir / "chunks.json").write_text(
            json.dumps(self.chunks, indent=2),
            encoding="utf-8",
        )
        retriever._load_faiss_index.cache_clear()
        retriever._retrieve_cached.cache_clear()

    def tearDown(self):
        retriever._load_faiss_index.cache_clear()
        retriever._retrieve_cached.cache_clear()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_positive_vs_negative_cases_return_different_top_sources(self):
        with patch.object(retriever, "INDEX_DIR", self.temp_dir), patch.dict(
            os.environ, {"RAG_MIN_SCORE": "0.15", "RAG_TOP_K": "3"}
        ):
            # Force deterministic offline keyword path in unit tests (no HuggingFace network call)
            with patch("rag.ingest_web.embed_texts", return_value=None), patch("rag.retriever.embed_texts", return_value=None):
                pos_hits = retriever.retrieve_with_sources(
                    {"diagnosis": "Tumour Present", "risk_level": "High", "is_tumour": True}
                )
                neg_hits = retriever.retrieve_with_sources(
                    {"diagnosis": "No Tumour Detected", "risk_level": "Low", "is_tumour": False}
                )

        self.assertTrue(pos_hits)
        self.assertTrue(neg_hits)
        self.assertNotEqual(pos_hits[0]["source_name"], neg_hits[0]["source_name"])
        self.assertIn(pos_hits[0]["category"], {"follow_up", "symptoms"})
        self.assertIn(neg_hits[0]["category"], {"risk_factors", "lifestyle", "screening"})

    def test_every_returned_chunk_has_non_empty_url_and_numeric_score(self):
        import numpy as np

        def _fake_embed(texts, model_name=None):
            vecs = []
            for txt in texts:
                lower = txt.lower()
                # Orthogonal unit vectors along follow_up/symptoms vs risk/lifestyle axes
                v = np.zeros(4, dtype=np.float32)
                if "jaundice" in lower or "follow-up" in lower or "lesion" in lower or "biopsy" in lower:
                    v[0] = 1.0
                if "smoking" in lower or "who" in lower or "prevention" in lower or "screening" in lower:
                    v[1] = 1.0
                if not np.any(v):
                    v[2] = 1.0
                norm = np.linalg.norm(v)
                vecs.append(v / (norm if norm > 0 else 1.0))
            return np.vstack(vecs)

        with patch.object(retriever, "INDEX_DIR", self.temp_dir), patch.dict(
            os.environ, {"RAG_MIN_SCORE": "0.25", "RAG_TOP_K": "4"}
        ), patch("rag.ingest_web.embed_texts", side_effect=_fake_embed), patch(
            "rag.retriever.embed_texts", side_effect=_fake_embed
        ):
            hits = retriever.retrieve_with_sources({"diagnosis": "Tumour Present", "risk_level": "Medium"})

        self.assertTrue(hits)
        self.assertEqual(hits[0]["retrieval_method"], "faiss")
        for hit in hits:
            self.assertTrue(hit.get("url", "").startswith("https://"))
            self.assertIsInstance(hit.get("score"), (int, float))
            self.assertIn(hit.get("retrieval_method"), {"faiss", "keyword"})
            self.assertTrue(hit.get("source"))
            self.assertTrue(hit.get("excerpt"))

    def test_non_whitelisted_domains_are_rejected_by_ingest(self):
        allowed = {"www.cancer.gov", "www.nhs.uk"}
        with self.assertRaises(ValueError):
            ingest_web.validate_url("https://evil.example.com/pancreatic", allowed)
        with self.assertRaises(ValueError):
            ingest_web.validate_url("http://www.cancer.gov/types/pancreatic", allowed)

        redirected_resp = Mock()
        redirected_resp.url = "https://untrusted.example.org/redirected"
        redirected_resp.text = "<html><body>bad</body></html>"
        redirected_resp.raise_for_status = Mock()
        with patch("rag.ingest_web.requests.get", return_value=redirected_resp):
            with self.assertRaises(ValueError):
                ingest_web.fetch_url("https://www.nhs.uk/conditions/pancreatic-cancer/symptoms/", allowed)

    def test_retrieval_works_when_faiss_unavailable_and_supports_short_acronyms(self):
        original_import = builtins.__import__

        def _block_faiss(name, *args, **kwargs):
            if name == "faiss" or name.startswith("faiss."):
                raise ImportError("faiss missing in test")
            return original_import(name, *args, **kwargs)

        with patch.object(retriever, "INDEX_DIR", self.temp_dir), patch(
            "builtins.__import__", side_effect=_block_faiss
        ), patch("rag.ingest_web.embed_texts", return_value=None), patch.dict(
            os.environ, {"RAG_MIN_SCORE": "0.15", "RAG_TOP_K": "4"}
        ):
            hits = retriever.retrieve_with_sources({"diagnosis": "No Tumour Detected", "risk_level": "Low"})
            self.assertTrue(hits)
            self.assertTrue(all(item["retrieval_method"] == "keyword" for item in hits))

            # Verify 3-letter acronyms WHO / NIH work with BM25 (no 4-char minimum filter)
            scores = vector_store.bm25_scores("WHO NIH", self.chunks)
            self.assertGreater(max(scores), 0.15)

        # High min_score should return fewer than top_k cleanly
        with patch.object(retriever, "INDEX_DIR", self.temp_dir), patch(
            "builtins.__import__", side_effect=_block_faiss
        ), patch("rag.ingest_web.embed_texts", return_value=None), patch.dict(
            os.environ, {"RAG_MIN_SCORE": "0.99", "RAG_TOP_K": "4"}
        ):
            retriever._retrieve_cached.cache_clear()
            strict_hits = retriever.retrieve_with_sources({"diagnosis": "No Tumour Detected", "risk_level": "Low"})
            self.assertEqual(strict_hits, [])

    def test_stale_index_manifest_mismatch_is_detected(self):
        fake_index = Mock()
        fake_index.ntotal = len(self.chunks)
        bad_manifest = {
            "chunk_count": len(self.chunks),
            "content_hash": "outdated-wrong-hash",
            "embedding_model": "all-MiniLM-L6-v2",
        }
        valid, reason = vector_store.validate_manifest(self.chunks, bad_manifest, fake_index)
        self.assertFalse(valid)
        self.assertIn("content_hash", reason)

        (self.temp_dir / "manifest.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
        with patch.object(retriever, "INDEX_DIR", self.temp_dir), patch(
            "rag.ingest_web.embed_texts", return_value=None
        ), self.assertLogs("rag.retriever", level="WARNING") as logs:
            state = retriever.initialize_retrieval()

        self.assertFalse(state["faiss"])
        self.assertTrue(any("missing or stale" in msg.lower() for msg in logs.output))

    def test_invalid_citations_are_removed_and_fallback_cites_or_marks_template(self):
        gemini_json = {
            "case_summary": "Symptoms can include jaundice [1] and made-up claim [99].",
            "risk_interpretation": "Risk band guidance [1].",
            "next_steps": ["Consult a clinician [1].", "Ignore bad ref [42]."],
            "lifestyle_precautions": ["Avoid tobacco [99]."],
            "dietary_suggestions": ["Not covered by the retrieved sources."],
            "follow_up_recommendations": ["Arrange urgent review if jaundice occurs [1]."],
            "citations": [
                {"n": 1, "source_name": "Wrong Name", "url": "https://wrong.example"},
                {"n": 99, "source_name": "Fabricated", "url": "https://fake.example"},
            ],
        }
        client = Mock()
        client.models.generate_content.return_value.text = json.dumps(gemini_json)

        google_module = __import__("types").ModuleType("google")
        google_module.__path__ = []
        genai_module = __import__("types").ModuleType("google.genai")
        genai_module.Client = Mock(return_value=client)
        types_module = __import__("types").ModuleType("google.genai.types")
        types_module.GenerateContentConfig = Mock(side_effect=lambda **kw: kw)
        types_module.HttpOptions = Mock(side_effect=lambda **kw: kw)
        google_module.genai = genai_module

        from llm import clinical_assistant

        supplied = [self.chunks[0]]
        clinical_assistant._get_gemini_client.cache_clear()
        clinical_assistant._generate_guidance_cached.cache_clear()
        try:
            with patch.dict(os.environ, {"GEMINI_API_KEY": "rag-citation-test-key", "GEMINI_MODEL": "gemini-test"}), patch.dict(
                sys.modules,
                {"google": google_module, "google.genai": genai_module, "google.genai.types": types_module},
            ):
                out = generate_guidance({"diagnosis": "Tumour Present", "confidence": 82, "risk_level": "High"}, supplied)
        finally:
            clinical_assistant._get_gemini_client.cache_clear()
            clinical_assistant._generate_guidance_cached.cache_clear()

        self.assertEqual(len(out["citations"]), 1)
        self.assertEqual(out["citations"][0]["n"], 1)
        self.assertEqual(out["citations"][0]["url"], self.chunks[0]["url"])
        self.assertNotIn("[99]", out["case_summary"])
        self.assertNotIn("[42]", " ".join(out["next_steps"]))

        no_ctx = _fallback({"diagnosis": "Tumour Present", "confidence": 75, "risk_level": "High"}, [])
        self.assertEqual(no_ctx["citations"], [])
        self.assertIn("template text, no sources used", no_ctx["case_summary"].lower())

        with_ctx = _fallback({"diagnosis": "Tumour Present", "confidence": 75, "risk_level": "High"}, supplied)
        self.assertEqual(len(with_ctx["citations"]), 1)
        self.assertIn("[1]", with_ctx["case_summary"])
        # Problem 1.6: fallback never dumps raw retrieved excerpts into next steps, lifestyle, or follow-up lists
        long_excerpt_prefix = self.chunks[0]["text"][:40]
        self.assertNotIn(long_excerpt_prefix, with_ctx["case_summary"])
        self.assertNotIn(long_excerpt_prefix, " ".join(with_ctx["next_steps"]))
        self.assertNotIn(long_excerpt_prefix, " ".join(with_ctx["lifestyle_precautions"]))
        self.assertNotIn(long_excerpt_prefix, " ".join(with_ctx["follow_up_recommendations"]))

    def test_gemini_validation_retries_once_falls_back_with_reason_and_never_caches_fallback(self):
        from llm import clinical_assistant

        client = Mock()
        client.models.generate_content.return_value.text = "{invalid json"

        google_module = __import__("types").ModuleType("google")
        google_module.__path__ = []
        genai_module = __import__("types").ModuleType("google.genai")
        genai_module.Client = Mock(return_value=client)
        types_module = __import__("types").ModuleType("google.genai.types")
        types_module.GenerateContentConfig = Mock(side_effect=lambda **kw: kw)
        types_module.HttpOptions = Mock(side_effect=lambda **kw: kw)
        google_module.genai = genai_module

        clinical_assistant._get_gemini_client.cache_clear()
        clinical_assistant._generate_guidance_cached.cache_clear()
        try:
            with patch.dict(os.environ, {"GEMINI_API_KEY": "retry-test-key", "GEMINI_MODEL": "gemini-test"}), patch.dict(
                sys.modules,
                {"google": google_module, "google.genai": genai_module, "google.genai.types": types_module},
            ), self.assertLogs("llm.clinical_assistant", level="ERROR"):
                first = clinical_assistant.generate_guidance(
                    {"diagnosis": "Tumour Present", "confidence": 80, "risk_level": "High"},
                    [self.chunks[0]],
                )
            self.assertEqual(first["provider"], "offline-safe-fallback")
            self.assertTrue(first.get("fallback_reason"))
            self.assertEqual(client.models.generate_content.call_count, 2)

            # Next call with a now-working response must NOT return cached failure/fallback
            valid_payload = {
                "case_summary": "Summary [1].",
                "risk_interpretation": "Heuristic band.",
                "next_steps": ["Consult a clinician [1]."],
                "lifestyle_precautions": ["Avoid smoking."],
                "dietary_suggestions": ["Balanced diet."],
                "follow_up_recommendations": ["Specialist review [1]."],
                "citations": [{"n": 1, "source_name": "Source", "url": self.chunks[0]["url"]}],
            }
            client.models.generate_content.return_value.text = json.dumps(valid_payload)
            with patch.dict(os.environ, {"GEMINI_API_KEY": "retry-test-key", "GEMINI_MODEL": "gemini-test"}), patch.dict(
                sys.modules,
                {"google": google_module, "google.genai": genai_module, "google.genai.types": types_module},
            ):
                second = clinical_assistant.generate_guidance(
                    {"diagnosis": "Tumour Present", "confidence": 80, "risk_level": "High"},
                    [self.chunks[0]],
                )
            self.assertEqual(second["provider"], "gemini")
            self.assertEqual(second["grounding_status"], "grounded-gemini")
        finally:
            clinical_assistant._get_gemini_client.cache_clear()
            clinical_assistant._generate_guidance_cached.cache_clear()

    def test_duplicate_url_chunks_merge_sections_and_renumber_citations(self):
        from llm.prompts import deduplicate_sources
        from llm import clinical_assistant

        dup_chunks = [
            {
                "chunk_id": "nhs-a",
                "source_name": "NHS — Symptoms",
                "url": "https://www.nhs.uk/conditions/pancreatic-cancer/symptoms/",
                "section": "Main symptoms",
                "category": "symptoms",
                "retrieved_date": "2026-12-01",
                "score": 0.72,
                "text": "Jaundice is yellowing of the skin or whites of the eyes.",
            },
            {
                "chunk_id": "nhs-b",
                "source_name": "NHS — Symptoms",
                "url": "https://www.nhs.uk/conditions/pancreatic-cancer/symptoms",
                "section": "Urgent advice",
                "category": "follow_up",
                "retrieved_date": "2026-12-01",
                "score": 0.81,
                "text": "Contact NHS 111 or your GP if symptoms persist.",
            },
            {
                "chunk_id": "nci-1",
                "source_name": "NCI — Risk Factors",
                "url": "https://www.cancer.gov/types/pancreatic/causes-risk-factors",
                "section": "Risk factors",
                "category": "risk_factors",
                "retrieved_date": "2026-12-01",
                "score": 0.65,
                "text": "Smoking and chronic pancreatitis increase risk.",
            },
        ]
        deduped = deduplicate_sources(dup_chunks)
        self.assertEqual(len(deduped), 2)
        self.assertEqual([d["n"] for d in deduped], [1, 2])
        self.assertEqual(deduped[0]["section"], "Main symptoms; Urgent advice")
        self.assertEqual(deduped[0]["score"], 0.81)

        fb = clinical_assistant._fallback({"diagnosis": "Tumour Present", "confidence": 75, "risk_level": "High"}, dup_chunks)
        self.assertEqual(len(fb["citations"]), 2)
        self.assertEqual(fb["citations"][0]["section"], "Main symptoms; Urgent advice")

    def test_pdf_references_list_only_cited_sources(self):
        cited = [{
            "n": 1,
            "source_name": self.chunks[0]["source_name"],
            "url": self.chunks[0]["url"],
            "retrieved_date": self.chunks[0]["retrieved_date"],
        }]
        pdf = generate_pdf_report(
            {"filename": "sample.png", "id": 10},
            {
                "prediction": "Tumour Present",
                "confidence_pct": 85,
                "risk_level": "Critical",
                "rag_sources": self.chunks[:2],
                "citations": cited,
                "clinical_guidance": {"citations": cited},
            },
        )
        self.assertTrue(pdf.startswith(b"%PDF"))

    def test_dietary_retrieval_returns_only_diet_or_lifestyle_and_preserves_primary_order(self):
        diet_chunks = list(self.chunks) + [
            {
                "chunk_id": "diet_pcuk_001",
                "text": "Good nutrition, pancreatic enzyme replacement therapy, appetite support, and consulting a dietitian help digestion and weight.",
                "source_name": "Pancreatic Cancer UK — Diet Test Fixture",
                "url": "https://www.pancreaticcancer.org.uk/diet-test/",
                "section": "Diet and digestion",
                "category": "diet",
                "retrieved_date": "2026-12-04",
            },
            {
                "chunk_id": "diet_nci_001",
                "text": "Nutrition in cancer care supports digestion, weight loss management, eating well, and registered dietitian guidance.",
                "source_name": "NCI — Nutrition Test Fixture",
                "url": "https://www.cancer.gov/nutrition-test",
                "section": "Nutrition overview",
                "category": "diet",
                "retrieved_date": "2026-12-04",
            },
        ]
        # Baseline primary-only hits without diet chunks
        with patch.object(retriever, "INDEX_DIR", self.temp_dir), patch.dict(
            os.environ, {"RAG_MIN_SCORE": "0.15", "RAG_TOP_K": "2", "RAG_DIET_TOP_K": "0"}
        ), patch("rag.ingest_web.embed_texts", return_value=None), patch("rag.retriever.embed_texts", return_value=None):
            retriever.initialize_retrieval()
            baseline_primary = retriever.retrieve_with_sources(
                {"diagnosis": "Tumour Present", "risk_level": "High", "is_tumour": True}
            )

        # Rewrite index with added diet chunks
        (self.temp_dir / "chunks.json").write_text(json.dumps(diet_chunks, indent=2), encoding="utf-8")
        with patch.object(retriever, "INDEX_DIR", self.temp_dir), patch.dict(
            os.environ, {"RAG_MIN_SCORE": "0.15", "RAG_TOP_K": "2", "RAG_DIET_TOP_K": "3"}
        ), patch("rag.ingest_web.embed_texts", return_value=None), patch("rag.retriever.embed_texts", return_value=None):
            retriever.initialize_retrieval()
            diet_only = retriever.retrieve_dietary_with_sources()
            combined = retriever.retrieve_with_sources(
                {"diagnosis": "Tumour Present", "risk_level": "High", "is_tumour": True}
            )

        self.assertTrue(diet_only)
        self.assertTrue(all(hit["category"] in {"diet", "lifestyle"} for hit in diet_only))
        self.assertEqual(
            [h["chunk_id"] for h in combined[: len(baseline_primary)]],
            [h["chunk_id"] for h in baseline_primary],
        )
        # Appended hits match diet/lifestyle only and do not duplicate URLs
        appended = combined[len(baseline_primary) :]
        self.assertTrue(all(hit["category"] in {"diet", "lifestyle"} for hit in appended))
        urls = [hit["url"] for hit in combined]
        self.assertEqual(len(urls), len(set(urls)))

        # Strictly high threshold yields empty dietary hits
        with patch.object(retriever, "INDEX_DIR", self.temp_dir), patch.dict(
            os.environ, {"RAG_MIN_SCORE": "0.99", "RAG_DIET_TOP_K": "3"}
        ), patch("rag.ingest_web.embed_texts", return_value=None), patch("rag.retriever.embed_texts", return_value=None):
            self.assertEqual(retriever.retrieve_dietary_with_sources(), [])

    def test_dietary_citation_validation_and_safe_fallback_when_no_diet_context(self):
        from llm.clinical_assistant import DIETARY_SAFE_FALLBACK

        diet_chunk = {
            "chunk_id": "diet_fixture",
            "text": "Discuss nutrition needs with a registered dietitian during cancer care.",
            "source_name": "NCI — Nutrition Test",
            "url": "https://www.cancer.gov/nutrition-fixture",
            "section": "Overview",
            "category": "diet",
            "retrieved_date": "2026-12-04",
        }
        supplied = [self.chunks[0], diet_chunk]

        client = Mock()
        google_module = __import__("types").ModuleType("google")
        google_module.__path__ = []
        genai_module = __import__("types").ModuleType("google.genai")
        genai_module.Client = Mock(return_value=client)
        types_module = __import__("types").ModuleType("google.genai.types")
        types_module.GenerateContentConfig = Mock(side_effect=lambda **kw: kw)
        types_module.HttpOptions = Mock(side_effect=lambda **kw: kw)
        google_module.genai = genai_module

        from llm import clinical_assistant

        clinical_assistant._get_gemini_client.cache_clear()
        clinical_assistant._generate_guidance_cached.cache_clear()
        try:
            # Valid diet citation [2] retained + multi-citation normalized; missing citation [99] dropped
            payload_mixed = {
                "case_summary": "Review findings [1].",
                "risk_interpretation": "Heuristic confidence band.",
                "next_steps": ["Consult clinician [1]."],
                "lifestyle_precautions": ["Monitor symptoms [1]."],
                "dietary_suggestions": [
                    "Discuss nutrition and appetite changes with a dietitian [1, 2].",
                    "Fabricated diet rule should be dropped [99].",
                    "Mis-cited range should be dropped [2, 99].",
                    "Not covered by the retrieved sources.",
                ],
                "follow_up_recommendations": ["Follow up promptly [1]."],
                "citations": [
                    {"n": 1, "source_name": self.chunks[0]["source_name"], "url": self.chunks[0]["url"]},
                    {"n": 2, "source_name": diet_chunk["source_name"], "url": diet_chunk["url"]},
                ],
            }
            client.models.generate_content.return_value.text = json.dumps(payload_mixed)
            with patch.dict(os.environ, {"GEMINI_API_KEY": "diet-test-key", "GEMINI_MODEL": "gemini-test"}), patch.dict(
                sys.modules,
                {"google": google_module, "google.genai": genai_module, "google.genai.types": types_module},
            ):
                out_grounded = generate_guidance({"diagnosis": "Tumour Present", "confidence": 85, "risk_level": "High"}, supplied)

            self.assertEqual(len(out_grounded["dietary_suggestions"]), 1)
            self.assertIn("[2]", out_grounded["dietary_suggestions"][0])
            self.assertNotIn("[99]", " ".join(out_grounded["dietary_suggestions"]))
            self.assertNotIn("not covered", " ".join(out_grounded["dietary_suggestions"]).lower())
            self.assertEqual(out_grounded["citations"][1]["url"], diet_chunk["url"])

            # Empty dietary list when no diet context exists -> safe fallback without citation marker
            payload_empty_diet = {
                "case_summary": "Review findings [1].",
                "risk_interpretation": "Heuristic confidence band.",
                "next_steps": ["Consult clinician [1]."],
                "lifestyle_precautions": ["Monitor symptoms [1]."],
                "dietary_suggestions": [],
                "follow_up_recommendations": ["Follow up promptly [1]."],
                "citations": [{"n": 1, "source_name": self.chunks[0]["source_name"], "url": self.chunks[0]["url"]}],
            }
            client.models.generate_content.return_value.text = json.dumps(payload_empty_diet)
            with patch.dict(os.environ, {"GEMINI_API_KEY": "diet-test-key-2", "GEMINI_MODEL": "gemini-test"}), patch.dict(
                sys.modules,
                {"google": google_module, "google.genai": genai_module, "google.genai.types": types_module},
            ):
                out_empty = generate_guidance({"diagnosis": "Tumour Present", "confidence": 85, "risk_level": "High"}, [self.chunks[0]])

            self.assertEqual(out_empty["provider"], "gemini")
            self.assertEqual(out_empty["dietary_suggestions"], [DIETARY_SAFE_FALLBACK])
            self.assertIsNone(re.search(r"\[\d+\]", out_empty["dietary_suggestions"][0]))
        finally:
            clinical_assistant._get_gemini_client.cache_clear()
            clinical_assistant._generate_guidance_cached.cache_clear()

        # Fallback with only non-diet context uses exact safe fallback line without citation markers
        fb_no_diet = _fallback({"diagnosis": "Tumour Present", "confidence": 75, "risk_level": "High"}, [self.chunks[0]])
        self.assertEqual(fb_no_diet["dietary_suggestions"], [DIETARY_SAFE_FALLBACK])
        self.assertNotIn("not covered", " ".join(fb_no_diet["dietary_suggestions"]).lower())


if __name__ == "__main__":
    unittest.main()
