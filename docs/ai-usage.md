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
Measured from `data/usage.json` after live end-to-end ingestion (24 verdict pages across `102994.pdf` and `104566.pdf`), `gemini-embedding-001` indexing (32 chunks), and live search verification:
- **Total tracked calls:** `187` (`31` succeeded, `156` failed during initial `gemini-3.8-flash` 503/504 spikes and `gemini-3.5-flash` 20 RPD free-tier quota checks)
- **Token totals:** `55,550` prompt tokens, `27,990` candidate tokens, `153,784` total tokens (including reasoning/thought tokens)
- **By model:**
  - `gemini-3.5-flash`: `91` calls (`24,680` prompt / `18,995` candidate / `92,347` total)
  - `gemini-3-flash-preview`: `8` calls (`9,866` prompt / `7,682` candidate / `30,645` total)
  - `gemini-3.8-flash`: `87` calls (`2,462` prompt / `1,313` candidate / `12,250` total — mostly transient 503/504 errors before switching models)
  - `gemini-embedding-001`: `1` batch call logged at pipeline index (`18,542` estimated prompt tokens for 32 chunks; search query calls also cached in `data/embed_cache.sqlite`)

## One Thing We Would Do Differently
Probe the live NKP site HTML, PDF page counts, and embedded PDF text layers *before* writing the first version of `nkp_scraper.py` and `pdf_pages.py`. Discovering upfront that NKP publishes 170–212 page full volumes with Kantipur mojibake and hosts working PDFs under `supremecourt.gov.np` would have avoided an initial 404 scraper run and a broken `devanagari_ratio` heuristic.
