# Support Ticket NLP/LLM Classification & Routing Pipeline (`ticketrouter`)

> **SYNTHETIC DATA NOTICE:** All datasets, training runs, and evaluation metrics in this repository are **100% synthetic** (generated with `example.com` emails and `555-01xx` phone numbers, or author-written synthetic examples). Never use this model on real customer tickets or real PII without independent validation.

## Overview

`ticketrouter` is an offline-first NLP classification, priority scoring, and team-routing pipeline for support tickets:
- **PII Redaction First (`redaction.py`)**: Redacts emails, phone numbers, Luhn-valid card numbers, and order/account IDs (`ORD-*`, `ACCT-*`) before feature extraction, logging, or API responses.
- **Leakage-Free Group Splitting (`pipeline.py`)**: Splits strictly by `group_id`/`template_id` so no template ever spans train, validation, and test. Vectorizers and scalers are fit on `TRAIN` only.
- **Four Models**: `dummy_majority`, `keyword_rules`, `tfidf_logreg` (word + char n-grams), and `tfidf_calibrated_svc`, plus a priority classifier.
- **Routing Engine (`router.py`) & Tiebreaker (`llm_provider.py`)**:
  - `security_incident` (or security keywords) always escalates to `urgent` + `security`.
  - Low-confidence tickets (`< validation_threshold`) route to `human_review`, optionally consulting an `LLMProvider` (defaults to deterministic `MockLLMProvider` labelled `"mock, no LLM"`). Invalid or out-of-enum LLM outputs fall back to `human_review`.
- **Untrusted Ticket Text**: Prompt-injection instructions inside tickets cannot alter enum-restricted teams/priorities or switch providers.

## Evaluation Summary (`synthetic; author-written; not real-world accuracy`)

- **Hard Set Final (`data/hard_set_final.jsonl`, 84 tickets — primary benchmark):** Selected `tfidf_calibrated_svc` achieves **`0.5907` macro-F1** (95% CI `[0.4649, 0.6903]`, Top-2 `0.8095`), compared to `tfidf_logreg` (`0.5718` `[0.4447, 0.6733]`), frozen `keyword_rules` (`0.2098`), and `dummy_majority` (`0.0357`).
- **Held-Out Template Sanity Check (`n=168`, easy synthetic templates):** Both `tfidf_calibrated_svc` and `tfidf_logreg` achieve `0.9455` macro-F1 (`[0.7922, 0.9870]`) and agree on all `168/168` held-out predictions (`0` differences), while differing on `12/84` tickets on `hard_set_final`. Treat the held-out template score strictly as a sanity check on easy synthetic data.
- **Human-Review Tradeoff (`tfidf_calibrated_svc` on `hard_set_final`):** Raising the confidence threshold from `0.40` (`83.33%` coverage, `64.29%` accuracy) to `0.60` (`47.62%` coverage, `82.50%` accuracy) or `0.70` (`27.38%` coverage, `91.30%` accuracy) routes uncertain tickets to `human_review`. See [Model Card](docs/model_card.md) for per-class F1 CIs and `hard_set_dev` error analysis.

## Setup & Startup Commands (Windows PowerShell)

```powershell
cd D:\Projects\SupportTicketPipeline
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install scikit-learn==1.10.0 pandas==3.1.2 numpy==2.5.5 pydantic==2.14.4 pydantic-settings==2.16.4 fastapi==0.167.0 "uvicorn[standard]==0.56.0" httpx==0.29.0 joblib==1.6.0 typer==0.29.3 pytest==9.2.0 pytest-cov==7.1.0 ruff==0.17.7
```

### CLI Usage

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m ticketrouter.cli generate --seed 42
.\.venv\Scripts\python.exe -m ticketrouter.cli train --seed 42
.\.venv\Scripts\python.exe -m ticketrouter.cli evaluate --seed 42 --hard-set data/hard_set_final.jsonl
.\.venv\Scripts\python.exe -m ticketrouter.cli classify "Charged twice on ORD-123456"
.\.venv\Scripts\python.exe -m ticketrouter.cli route data\hard_set_final.jsonl
```

### FastAPI Server

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m uvicorn ticketrouter.api:app --host 127.0.0.1 --port 8000
```

Endpoints: `GET /api/health`, `POST /api/tickets/classify`, `POST /api/tickets/route`, `POST /api/tickets/batch`, `GET /api/model/info`. CORS is restricted to `http://localhost:5173`.

## Security & Model Artifact Note

- `joblib` model bundles are stored locally under `models/` (gitignored) and verified against a SHA-256 hash in `ticket_bundle.meta.json`. **Unpickling untrusted `joblib`/pickle files is unsafe**; never load artifacts from untrusted sources.

## Documentation & Pending Work

- [Architecture](docs/architecture.md)
- [ML Methodology](docs/ml_methodology.md)
- [Model Card](docs/model_card.md)
- [Verification Matrix](docs/verification_matrix.md)
- **Pending (COULD tier):** React/TypeScript dashboard, live real-LLM run with an API key, `sentence-transformers` embeddings, drift monitoring, Docker.
