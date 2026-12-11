# PancreaAI — Pancreatic Tumour Detection & Clinical Decision Support

PancreaAI is a split **Flask REST Backend + Thin Flask UI Frontend** web platform for pancreatic CT scan screening, tumour localisation and segmentation, explainable feature analysis, source-grounded clinical RAG + optional Gemini guidance, nearby specialist hospital discovery, and de-identified 6-page A4 PDF reporting.

> **Medical Disclaimer:** PancreaAI is a research and educational decision-support tool. It is **not** a certified medical device, medical diagnosis, or treatment prescription. Always review findings with a qualified radiologist or clinician.

---

## Project Structure

```text
pancreaAI/
├── backend/                          # Standalone Flask ML + Clinical REST API (port 5000)
│   ├── app.py                        # API routes, CORS, upload limits, non-blocking startup init
│   ├── clinical_service.py           # Risk assessment, RAG retrieval, LLM guidance & hospital search
│   ├── models/                       # ResNet-18 classifier, Swin-Tiny localizer, nnU-Net segmenter
│   ├── preprocessing/                # DICOM (.dcm), NIfTI (.nii/.nii.gz), PNG/JPG preprocessing
│   ├── inference/predict_pipeline.py # Ensemble inference + safe startup HF Hub weight downloader
│   ├── recommendation/               # OpenStreetMap Overpass + Nominatim & curated hospital ranking
│   ├── rag/                          # sources.json allowlist, ingest_web.py & FAISS/BM25 retriever
│   ├── llm/                          # Grounded prompts, optional Gemini JSON client & safe fallback
│   ├── utils/                        # Risk/confidence engines, XAI summaries, ReportLab PDF builder
│   ├── assets/fonts/                 # Bundled DejaVu Sans TTF fonts for Unicode PDF glyphs (mm²)
│   ├── database/                     # Supabase / PostgreSQL connection pool + in-memory fallback
│   ├── datasets/                     # thresholds.json + trained model metric JSONs (.pth excluded)
│   ├── scripts/                      # Offline calibration & training scripts
│   ├── tests/                        # Unit tests (test_clinical_support.py, test_rag.py, test_pdf_report.py, test_deployment_config.py)
│   ├── Dockerfile
│   ├── .dockerignore
│   ├── requirements.txt
│   └── .env.example
│
├── frontend/                         # Thin Flask UI server (port 5001) — zero ML/DB/RAG imports
│   ├── app.py                        # UI pages + same-origin HTTP/PDF proxy routes
│   ├── api_client.py                 # Single BackendAPIClient reading API_BASE_URL / BACKEND_URL
│   ├── templates/                    # base.html, index.html, upload.html, history.html, dashboard.html, error.html
│   ├── Dockerfile
│   ├── .dockerignore
│   ├── requirements.txt
│   └── .env.example
│
├── docker-compose.yml                # Multi-service setup with healthchecks & persistent caches
├── .dockerignore
└── .gitignore
```

---

## Model Weights (Hugging Face Hub)

Trained PyTorch weights (`resnet18_classifier.pth` ~123.6 MB, `swin_localizer.pth` ~105.9 MB, `nnunet_segmenter.pth` ~31.0 MB) are excluded from Git and Docker images (`*.pth`) and hosted in the **public** Hugging Face repository `srikanth2210/pancreaai-models`.

At startup, `initialize_models()` in `backend/inference/predict_pipeline.py` uses `huggingface_hub.hf_hub_download` to download missing `.pth` files automatically into `TRAINED_MODELS_DIR` using `HF_MODEL_REPO_ID=srikanth2210/pancreaai-models` and `HF_MODEL_REVISION=main` when `AUTO_DOWNLOAD_MODELS=true`. **No per-file URLs or Hugging Face tokens are needed** for the public repository (existing local weight files in `TRAINED_MODELS_DIR` are skipped cleanly). If weights are unavailable or a download fails, startup logs an error and keeps running while `/health` reports exact `models` readiness booleans.

*(Maintainer note — updating weights on Hugging Face Hub):*
```bash
pip install huggingface_hub
huggingface-cli login
huggingface-cli repo create pancreaai-models --type model

huggingface-cli upload srikanth2210/pancreaai-models backend/datasets/trained_models/resnet18_classifier.pth resnet18_classifier.pth
huggingface-cli upload srikanth2210/pancreaai-models backend/datasets/trained_models/swin_localizer.pth swin_localizer.pth
huggingface-cli upload srikanth2210/pancreaai-models backend/datasets/trained_models/nnunet_segmenter.pth nnunet_segmenter.pth
```

---

## Configuration

> **Security Note:** Place real secrets, API keys, tokens, and database credentials only in your gitignored local `.env` files (`backend/.env`, `frontend/.env`) locally or in your cloud host's environment/secrets settings — **never** commit real keys to Git.

### Backend (`backend/.env`)

| Group | Variable | Default / Placeholder | Purpose |
|---|---|---|---|
| **Database** | `SUPABASE_URL`, `SUPABASE_KEY`, `DATABASE_URL` | *(empty)* | Optional Supabase/PostgreSQL storage; blank enables in-memory fallback |
| **Database** | `SUPABASE_TIMEOUT_SECONDS`, `DATABASE_POOL_SIZE`, `DATABASE_CONNECT_TIMEOUT_SECONDS` | `2`, `8`, `2` | Connection timeout and pool settings |
| **Flask** | `SECRET_KEY` | `change-this-to-a-random-secret` | Required strong secret when `FLASK_DEBUG=0` (startup fails fast on placeholders) |
| **Flask** | `FLASK_DEBUG`, `HOST`, `PORT` | `0`, `0.0.0.0`, `5000` | Server bind address and port |
| **Flask** | `CORS_ORIGINS` | `http://localhost:5001,http://127.0.0.1:5001` | Comma-separated allowed frontend origins (also accepts `CORS_ALLOWED_ORIGINS`; avoid `*` in production) |
| **Flask** | `MAX_UPLOAD_MB`, `ALLOWED_EXTENSIONS`, `PRELOAD_MODELS_ON_STARTUP` | `50`, `.dcm,.nii,.gz,.png,.jpg,.jpeg`, `true` | Upload validation & non-blocking daemon warmup flag |
| **Flask** | `UPLOAD_DIR`, `RESULTS_DIR` | `uploads`, `results` | Writable directories relative to `backend/` |
| **Models** | `TRAINED_MODELS_DIR`, `THRESHOLDS_FILE` | `datasets/trained_models`, `datasets/thresholds.json` | Model weights directory and calibrated threshold config |
| **Models** | `CNN_MODEL_PATH`, `SWIN_MODEL_PATH`, `NNUNET_MODEL_PATH` | `datasets/trained_models/*.pth` | Optional relative/absolute checkpoint paths resolved against `backend/` |
| **Models** | `AUTO_DOWNLOAD_MODELS`, `HF_MODEL_REPO_ID`, `HF_MODEL_REVISION` | `true`, `srikanth2210/pancreaai-models`, `main` | Public Hugging Face Hub `hf_hub_download` settings (no token or per-file URLs needed; pin `HF_MODEL_REVISION` to a commit hash in production) |
| **Models** | `MODEL_DOWNLOAD_TIMEOUT_SECONDS` *(+ optional `HF_TOKEN`)* | `120` | Direct fallback download timeout; set `HF_TOKEN` in host env only if pointing to a private repo |
| **Gemini** | `GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_TIMEOUT_MS` | *(empty)*, `gemini-2.5-flash`, `15000` | Optional Gemini JSON guidance (blank uses offline cited fallback) |
| **Risk bands** | `RISK_MEDIUM_PERCENT`, `RISK_HIGH_PERCENT`, `RISK_CRITICAL_PERCENT` | `40`, `70`, `85` | Heuristic confidence-band cutoffs |
| **RAG** | `RAG_EMBEDDING_MODEL`, `RAG_SOURCES_FILE`, `RAG_INDEX_DIR` | `all-MiniLM-L6-v2`, `rag/sources.json`, `rag/index` | Embedding model, allowlisted sources file, and FAISS index directory |
| **RAG** | `RAG_TOP_K`, `RAG_MIN_SCORE`, `RAG_AUTO_INGEST_ON_STARTUP` | `4`, `0.3`, `true` | Top-k cutoff, minimum similarity threshold, and auto-rebuild in background when `rag/index` is absent |

### Frontend (`frontend/.env`)

| Variable | Default / Placeholder | Purpose |
|---|---|---|
| `API_BASE_URL` | `http://127.0.0.1:5000` | Backend API base URL (also falls back to `BACKEND_URL`) |
| `BACKEND_URL` | `http://127.0.0.1:5000` | Optional alias for `API_BASE_URL` |
| `SECRET_KEY` | `change-this-to-a-random-secret` | Required strong secret when `FLASK_DEBUG=0` |
| `HOST`, `PORT`, `FLASK_DEBUG` | `0.0.0.0`, `5001`, `0` | UI server bind host, port, and debug toggle |
| `API_TIMEOUT_SECONDS`, `MAX_UPLOAD_MB` | `120`, `50` | HTTP client timeout and upload size cap |

---

## Local Setup

### 1. Start the Backend (`http://127.0.0.1:5000`)

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # PowerShell: Copy-Item .env.example .env
```

Set a strong `SECRET_KEY` in `backend/.env` (required when `FLASK_DEBUG=0`), optionally build the grounded RAG index ahead of time, and start the server:
```bash
python -m rag.ingest_web
python app.py
```

### 2. Start the Frontend (`http://127.0.0.1:5001`)

In a second terminal:
```bash
cd frontend
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # PowerShell: Copy-Item .env.example .env
```

Set a strong `SECRET_KEY` and `API_BASE_URL=http://127.0.0.1:5000` in `frontend/.env`, then run:
```bash
python app.py
```

Open **http://127.0.0.1:5001** in your browser.

---

## Docker Compose

1. Create both environment files and replace the placeholder `SECRET_KEY` values:
   ```bash
   cp backend/.env.example backend/.env
   cp frontend/.env.example frontend/.env
   ```
2. Set `HF_MODEL_REPO_ID` (and `HF_TOKEN` if private) plus a generated random `SECRET_KEY` in `backend/.env` and `frontend/.env`.
3. Build and start both containers:
   ```bash
   docker compose up --build
   ```

`docker-compose.yml` configures persistent named volumes (`model_weights`, `hf_cache`, `rag_index`, `uploads_data`) so `.pth` checkpoints and Hugging Face embeddings are cached across container restarts, verifies backend `/health` before starting `frontend`, and proxies frontend API calls to `http://backend:5000`.

---

## Cloud Deployment (Hugging Face Spaces, Railway, Render)

> **Resource Requirement Note:** Free tiers capped at **512 MB RAM** (such as Render Free or tiny starter containers) are **too small** for the backend (PyTorch + torchvision + timm + SentenceTransformers + FAISS + 3 checkpoints in RAM). Provision **at least 2 GB RAM (4 GB recommended)** for the backend container; the lightweight frontend container runs comfortably on **512 MB RAM**.

### Hugging Face Spaces (Docker)
- **Backend Space:** Create a **Docker** Space using `backend/` (`backend/Dockerfile`). Set `PORT=7860`, `FLASK_DEBUG=0`, strong `SECRET_KEY`, `HF_MODEL_REPO_ID`, optional `HF_TOKEN`, `CORS_ORIGINS=<your-frontend-url>`, and database/Gemini secrets as Space Secrets.
- **Frontend Space:** Create a second **Docker** Space using `frontend/` (`frontend/Dockerfile`) with `PORT=7860`, `FLASK_DEBUG=0`, strong `SECRET_KEY`, and `API_BASE_URL=https://<your-backend-space>.hf.space`.

### Railway / Render
- Deploy `backend/` and `frontend/` as two separate services from this repository, pointing each service's Root Directory to `backend` or `frontend` cleanly using their respective `Dockerfile`s.
- Both containers bind to `0.0.0.0:$PORT` automatically using Gunicorn:
  - Backend: `gunicorn app:app --bind 0.0.0.0:${PORT:-5000} --workers 1 --threads 4 --timeout 120` *(use `--workers 1` so models load once in memory per instance)*
  - Frontend: `gunicorn app:app --bind 0.0.0.0:${PORT:-5001} --workers 2 --threads 4 --timeout 120`
- Set `CORS_ORIGINS` on the backend to your exact HTTPS frontend domain, and `API_BASE_URL` on the frontend to your backend HTTPS URL.

---

## Running Tests & RAG Ingestion

```bash
cd backend
pytest -v tests/
python -m rag.ingest_web
```

---

## Deployment Checklist

- [ ] Replace `SECRET_KEY` in both `backend/.env` and `frontend/.env` with strong random values (keep `FLASK_DEBUG=0`).
- [ ] Upload `resnet18_classifier.pth`, `swin_localizer.pth`, and `nnunet_segmenter.pth` to Hugging Face Hub and set `HF_MODEL_REPO_ID` (+ `HF_TOKEN` if private).
- [ ] Set `CORS_ORIGINS` on the backend to your exact production frontend origin(s) (no `*` wildcard in production).
- [ ] Set `API_BASE_URL` on the frontend to your reachable backend URL.
- [ ] Configure `SUPABASE_URL` / `SUPABASE_KEY` / `DATABASE_URL` if persistent history across restarts is needed, and optional `GEMINI_API_KEY`.
- [ ] Provision `>= 2 GB` RAM (`4 GB` recommended) for the backend container; verify `GET /health` returns `200` and `"models_ready": true`.
- [ ] Confirm `git status --short` contains no `.env`, `.pth`, uploaded CT scans, generated PDFs, or legacy duplicate folders before pushing.
