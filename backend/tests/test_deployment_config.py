"""Deployment readiness, startup resilience, env config, and hygiene tests."""

from __future__ import annotations

import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app as backend_app
from inference import predict_pipeline
from rag import retriever


class DeploymentConfigTests(unittest.TestCase):
    def test_initialize_models_does_not_crash_when_weights_or_downloads_fail(self):
        with tempfile.TemporaryDirectory() as missing_dir, patch.object(
            predict_pipeline, "CNN_MODEL_PATH", Path(missing_dir) / "missing_cnn.pth"
        ), patch.object(
            predict_pipeline, "SWIN_MODEL_PATH", Path(missing_dir) / "missing_swin.pth"
        ), patch.object(
            predict_pipeline, "NNUNET_MODEL_PATH", Path(missing_dir) / "missing_nnunet.pth"
        ), patch.object(
            predict_pipeline, "_MODELS_INITIALIZED", False
        ), patch.object(
            predict_pipeline, "_MODEL_INIT_RESULT", None
        ), patch.object(
            predict_pipeline, "_cached_cnn_model", None
        ), patch.object(
            predict_pipeline, "_cached_swin_model", None
        ), patch.object(
            predict_pipeline, "_cached_nnunet_model", None
        ), patch.object(
            predict_pipeline, "_ensure_model_weights", side_effect=RuntimeError("network down")
        ):
            with self.assertLogs("inference.predict_pipeline", level="ERROR") as logs:
                state = predict_pipeline.initialize_models()

        self.assertEqual(state, {"cnn": False, "swin": False, "nnunet": False})
        self.assertTrue(any("degraded heuristic mode" in msg.lower() for msg in logs.output))

    def test_ensure_rag_index_ready_rebuilds_only_when_chunks_missing(self):
        with tempfile.TemporaryDirectory() as empty_dir, patch.object(
            retriever, "INDEX_DIR", Path(empty_dir)
        ), patch("rag.ingest_web.ingest") as ingest_mock, patch.object(
            retriever, "initialize_retrieval", return_value={"documents": 0, "faiss": False, "method": "keyword"}
        ):
            retriever.ensure_rag_index_ready(auto_ingest=True)
            ingest_mock.assert_called_once()

            (Path(empty_dir) / "chunks.json").write_text('[{"text": "sample"}]', encoding="utf-8")
            ingest_mock.reset_mock()
            retriever.ensure_rag_index_ready(auto_ingest=True)
            ingest_mock.assert_not_called()

    def test_non_blocking_startup_and_health_endpoint_report_status(self):
        client = backend_app.app.test_client()
        resp = client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertIn("models", data)
        self.assertIn("models_ready", data)
        self.assertIn("rag", data)
        self.assertIn("llm", data)
        self.assertIn("configured", data["llm"])
        self.assertIn("last_status", data["llm"])

    def test_production_secret_key_rejects_placeholders(self):
        with patch.object(backend_app, "FLASK_DEBUG", False), patch.dict(
            os.environ, {"SECRET_KEY": "change-this-to-a-random-secret", "TESTING": ""}
        ), patch.dict(sys.modules):
            sys.modules.pop("unittest", None)
            sys.modules.pop("pytest", None)
            with self.assertRaises(RuntimeError):
                backend_app._load_secret_key()

    def test_gitignore_dockerignore_and_env_examples_hygiene(self):
        gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertNotIn("\n.gitignore\n", f"\n{gitignore}\n")
        for pat in (
            ".env",
            "**/.env",
            "*.pth",
            "uploads/",
            "results/",
            "logs/",
            "__pycache__/",
            ".venv/",
            "execution_images/",
            "images/",
            "pancreatic_tumor_detection/",
            "backend/rag/index/",
            "datasets/DATASET/",
        ):
            self.assertIn(pat, gitignore)

        dockerignore = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")
        for pat in ("*.pth", "pancreatic_tumor_detection", "datasets/DATASET", ".venv", ".git"):
            self.assertIn(pat, dockerignore)

        backend_env_ex = (REPO_ROOT / "backend" / ".env.example").read_text(encoding="utf-8")
        self.assertNotIn("pancreatic_tumor_detection", backend_env_ex)
        for absent_key in ("CNN_MODEL_URL", "SWIN_MODEL_URL", "NNUNET_MODEL_URL"):
            self.assertNotIn(absent_key, backend_env_ex)
        for key in (
            "TRAINED_MODELS_DIR=datasets/trained_models",
            "AUTO_DOWNLOAD_MODELS=true",
            "HF_MODEL_REPO_ID=srikanth2210/pancreaai-models",
            "no token is needed",
            "RAG_INDEX_DIR=rag/index",
            "RAG_TOP_K=4",
            "RAG_MIN_SCORE=0.3",
            "GEMINI_API_KEY=",
            "GEMINI_MODEL=gemini-3.5-flash-lite",
            "PORT=5000",
            "FLASK_DEBUG=0",
            "CORS_ORIGINS=",
        ):
            self.assertIn(key, backend_env_ex)

        frontend_env_ex = (REPO_ROOT / "frontend" / ".env.example").read_text(encoding="utf-8")
        for key in ("API_BASE_URL=", "BACKEND_URL=", "SECRET_KEY=", "PORT="):
            self.assertIn(key, frontend_env_ex)

        self.assertIsNone(re.search(r"AIza[0-9A-Za-z\-_]{20,}", backend_env_ex))


if __name__ == "__main__":
    unittest.main()
