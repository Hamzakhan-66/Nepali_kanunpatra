# AGENTS.md — Nepali Legal RAG (NKP Verdicts)

Project-specific instructions for coding agents working in this repository.

## Stack & Layout
- **Language:** Python 3.11+ (`requirements.txt`, pinned)
- **LLM / VLM / Embeddings:** Google Gemini (`google-genai` SDK), configured strictly via environment variables (`GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_EMBED_MODEL`). Never hardcode model names.
- **Vector Store & Lexical Retrieval:** Qdrant (`qdrant-client`) + BM25 (`rank-bm25`) fused with Reciprocal Rank Fusion (RRF).
- **PDF & OCR:** PyMuPDF (`fitz`) for text-layer inspection and page rasterization; Gemini VLM per-page OCR with fallback ladder (`L1` -> `L2` -> `L3` strip split -> `L4` Tesseract `nep+hin` -> `L5` HITL review queue).
- **API:** FastAPI + Pydantic v2 (`uvicorn legal_rag.api.main:app`).
- **Containerization:** `Dockerfile` + `docker-compose.yml` (`qdrant`, `pipeline`, `api`).

Key paths:
- `src/legal_rag/` — application source
- `prompts/` — versioned prompt templates + `CHANGELOG.md`
- `data/raw/` — downloaded NKP PDFs
- `data/ocr/` — per-page OCR outputs & raw model responses
- `data/processed/` — structured verdict JSONs
- `data/review_queue/` — HITL items
- `docs/` — `ai-usage.md`, `ai-failures.md`
- `tests/` — pytest unit and smoke tests

## Core Engineering Policies
1. **Deterministic over LLM:** Dates (BS calendar), case numbers, section numbers, paragraph (`प्रकरण`) boundaries, validation rules, and deterministic `uuid5` chunk IDs MUST be implemented in deterministic Python code. The LLM is used strictly for OCR text transcription, constrained gap-filling (verified against source text >= 0.9 fuzzy substring match), and query expansion.
2. **Free-tier Gemini resilience:** Every Gemini call goes through `gemini_client.py` with rate limiting (`GEMINI_RPM`), retry + exponential backoff + jitter on 429/503/transient errors, and accurate token usage logging to `data/usage.json`. Never send a whole PDF to Gemini; process one page (or strip) per request.
3. **Devanagari / Unicode discipline:** Always normalize text with `unicodedata.normalize("NFC", text)`. Always open text/JSON files with `encoding="utf-8"`. Always serialize JSON with `ensure_ascii=False`.
4. **Never fabricate logs or outputs:** Never invent token counts, failure logs, OCR outputs, or test passes. Every entry in `docs/ai-failures.md` and `data/usage.json` must reflect real observed runs.
5. **Commit hygiene:** Commit phase-by-phase with honest commit messages (including encountered issues and fixes). Never squash commits. Never commit `.env` or API keys.

## Commands
- Run tests: `PYTHONPATH=src pytest -v`
- Run full pipeline: `PYTHONPATH=src python -m legal_rag.pipeline run --all`
- Run HITL CLI: `PYTHONPATH=src python -m legal_rag.remediation.review list`
- Run API locally: `PYTHONPATH=src uvicorn legal_rag.api.main:app --host 0.0.0.0 --port 8000`
- Run via Docker: `docker compose up --build`
