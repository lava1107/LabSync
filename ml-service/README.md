# Clinical Extraction & Safety Service (`ml-service`)

Python FastAPI microservice handling multimodal prescription/lab extraction, confidence-gated normalization, deterministic drug-interaction verification (RxNorm + OpenFDA + local DDInter-aligned dataset), and plain-language lab trend summaries.

## Setup

```bash
cd ml-service
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
copy .env.example .env
```

Set `GEMINI_API_KEY` in `.env` before calling `/extract-document` or LLM-backed `/explain-labs` phrasing.

## Run Locally

```bash
uvicorn app.main:app --reload --port 8000
```

Interactive Swagger documentation is available at `http://localhost:8000/docs`.

## Endpoints
- `GET /health` — Service health check
- `POST /extract-document` — Extracts structured medications or biomarkers from an image or PDF with per-field confidence gating
- `POST /check-interactions` — Deterministic drug-drug and drug-food safety check backed by local rules + RxNorm + OpenFDA
- `POST /explain-labs` — Longitudinal biomarker trend summary and patient doctor-visit questions

## Run Tests

```bash
pytest -v
```
