# AI Usage Report

## Models & Tools Used
- **Coding Agent:** Gemini 4 Hydrogen (High) via Antigravity IDE.
- **Runtime VLM / LLM (configured via env vars):** `GEMINI_MODEL=gemini-2.5-flash` (`src/legal_rag/config.py`), `GEMINI_EMBED_MODEL=gemini-embedding-001` via `google-genai==2.14.0`.

## AI-Generated vs Hand-Verified Components
- **AI-generated scaffolding & modules:** Project layout (`Dockerfile`, `docker-compose.yml`), `gemini_client.py`, `ocr_gemini.py`, regex parsers (`metadata.py`, `sections.py`, `citations.py`), `prakaran_chunker.py`, `qdrant_store.py`, `hybrid.py`, FastAPI routes (`api/main.py`), `act_niyamawali.py`, `pytest` unit/smoke tests, and documentation.
- **Direct empirical inspection & manual debugging during build:**
  - Probed `https://nkp.gov.np/nkppdf`, `/bulletin`, and `/browse_monthly` live to uncover the F5 WAF header rejection, the 404 on `nkp.gov.np//publication/materials/*.pdf`, and the working `supremecourt.gov.np` mirror.
  - Inspected raw PyMuPDF text layers of downloaded NKP PDFs (`102994.pdf`, `104566.pdf`), revealing Kantipur/Preeti legacy-font mojibake and 12–14 page cover/TOC front matter before Verdict #1.
  - Probed `qdrant-client==1.20.0` (`QdrantClient.query_points`) and `google-genai==2.14.0` (`HarmCategory`, `Part.from_bytes`) signatures directly against the installed libraries before finalizing callers.

## Runtime API / Token Spend (`data/usage.json`)
- During this build session, `GEMINI_API_KEY` was not configured in the local `.env`, so **0 live Gemini API tokens** were spent (`data/usage.json` is not yet populated; all Gemini OCR/LLM/embedding paths were verified via unit tests with mocked responses and the offline pipeline quarantine run).
- When `GEMINI_API_KEY` is supplied in `.env` and `docker compose up --build` (or `python -m legal_rag.pipeline run --all`) runs with `OCR_MAX_PAGES=8` across 2 PDFs (16 pages total), `GeminiClient.usage` (`UsageTracker`) writes actual prompt, candidate, and total token counts per model to `data/usage.json`.

## One Thing We Would Do Differently
Probe the live NKP site HTML, PDF page counts, and embedded PDF text layers *before* writing the first version of `nkp_scraper.py` and `pdf_pages.py`. Discovering upfront that NKP publishes 170–212 page full volumes with Kantipur mojibake and hosts working PDFs under `supremecourt.gov.np` would have avoided an initial 404 scraper run and a broken `devanagari_ratio` heuristic.
