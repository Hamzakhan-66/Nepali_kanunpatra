# Nepali Legal RAG — Nepal Kanoon Patrika (NKP) Verdicts

End-to-end ingestion, resilient Gemini VLM + Tesseract OCR, Bikram Sambat validation, HITL remediation, `प्रकरण`-level chunking, and hybrid BM25 + Qdrant search API for Supreme Court of Nepal verdicts.

## Architecture Overview

```
  nkp.gov.np / supremecourt.gov.np (or local data/raw/*.pdf)
         │
         ▼
  [1. Scraper & PyMuPDF Page Check] ──► rejects Preeti/Kantipur mojibake text layers
         │
         ▼
  [2. Resilient Per-Page OCR Ladder]
     L1 (Gemini full page) ─► L2 (alt prompt + relaxed safety)
       ─► L3 (3 horizontal strips, 5% overlap) ─► L4 (Tesseract nep+hin) ─► L5 (HITL)
         │
         ▼
  [3. Deterministic Normalization & Hybrid Parsing]
     NFC + ०-९↔0-9 + regex metadata/sections/monotonic प्रकरण + grounded LLM fallback
         │
         ▼
  [4. Validation Rules & Remediation] ──► failed/needs_review ──► data/review_queue/ (HITL CLI)
         │ (quarantine gate: passed* only)
         ▼
  [5. प्रकरण Chunker + Indexers]
     uuid5 chunks ──► Gemini Embeddings (SQLite cache) ─► Qdrant
                  └──► Nepali Stopword Tokenizer ───────► BM25 (bm25.pkl)
         │
         ▼
  [6. FastAPI Search Service] (/api/v1/verdicts/search)
     glossary.json + Gemini query rewrite ──► Dense + BM25 ──► RRF (k=60)
```

---

## Prerequisites
- **Docker & Docker Compose** (recommended one-command run)
- OR **Python 3.11+** with `tesseract-ocr` (`nep`, `hin`) for local execution
- **Google Gemini API Key** (free tier supported)

---

## Environment Variables (`.env`)

Copy `.env.example` to `.env` and fill in your key:

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | *(required for live OCR/embed)* | Google AI Studio API key |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Gemini VLM/LLM model name |
| `GEMINI_EMBED_MODEL` | `gemini-embedding-001` | Gemini multilingual embedding model |
| `GEMINI_RPM` | `8` | Free-tier requests-per-minute cap |
| `OCR_MAX_PAGES` | `8` | Max pages per PDF per run (`0` = all pages; full NKP issues are 170–212 pages) |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant endpoint (`http://qdrant:6333` in Docker Compose) |
| `QDRANT_COLLECTION` | `verdict_chunks` | Qdrant collection name |
| `DATA_DIR` | `data` | Data directory (`/app/data` in Docker Compose) |

---

## Quick Start (Docker Compose)

```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=...
docker compose up --build
```

This starts `qdrant`, runs `pipeline` (`python -m legal_rag.pipeline run --all`) once, and starts `api` on `http://localhost:8000`.
Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

---

## Running Steps Individually (Local Python)

```bash
python -m venv .venv
# Activate .venv, then:
pip install -r requirements.txt
export PYTHONPATH=src   # PowerShell: $env:PYTHONPATH="src"

# 1. Scrape >=2 NKP PDFs into data/raw/
python -m legal_rag.scraper.nkp_scraper

# 2. Run full ingestion + validation + chunking + indexing pipeline
python -m legal_rag.pipeline run --all --max-pages 8

# 3. Run fault-injection observability demo (writes data/ingestion_error_log.demo.json)
python -m legal_rag.validation.demo_faults

# 4. Serve FastAPI locally
uvicorn legal_rag.api.main:app --host 0.0.0.0 --port 8000
```

---

## Where Outputs Land
- `data/raw/` — Downloaded NKP PDFs and `manifest.json`
- `data/ocr/<doc_id>/` — Per-page PNGs, `page_<n>.<level>.json` raw responses, `full.txt`
- `data/processed/<doc_id>.json` — Structured verdict metadata, `प्रकरण` paragraphs, citations, and chunks
- `data/ingestion_error_log.json` — Structured validation error log (`high` / `medium` / `low`)
- `data/ingestion_error_log.demo.json` — Synthetic fault-injection demonstration log
- `data/review_queue/<doc_id>.json` — Unresolved HITL items
- `data/corrections.jsonl` — Append-only HITL human corrections log
- `data/usage.json` — Gemini API call & token accounting
- `data/act_rule_links.json` — Prototype Act ↔ Niyamawali links
- `data/embed_cache.sqlite` & `data/bm25.pkl` — Embedding cache and BM25 index

---

## API Usage (`curl` Examples)

See `examples/search_requests.sh`:

```bash
# Health check
curl -sS http://localhost:8000/health | python -m json.tool

# Hybrid search with metadata filters
curl -sS -X POST http://localhost:8000/api/v1/verdicts/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "अन्तरिम आदेश जारी हुने आधार र शर्तहरू के के हुन्?",
    "top_k": 5,
    "filters": {"year_bs": "2080", "bench_type": "संयुक्त इजलास"},
    "use_hybrid": true
  }' | python -m json.tool

# Vague / colloquial query expansion
curl -sS -X POST http://localhost:8000/api/v1/verdicts/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "कसैले मलाई ठगी गर्‍यो र जग्गा हडप्यो भने के कानूनी उपचार पाइन्छ?",
    "top_k": 5,
    "use_hybrid": true
  }' | python -m json.tool
```

---

## Running Tests

```bash
PYTHONPATH=src pytest -v
```

---

## HITL Review Queue CLI

```bash
# List queued documents
PYTHONPATH=src python -m legal_rag.remediation.review list

# Inspect errors & OCR context for a document
PYTHONPATH=src python -m legal_rag.remediation.review show <doc_id>

# Patch a field, revalidate, append to corrections.jsonl, and re-index that document
PYTHONPATH=src python -m legal_rag.remediation.review resolve <doc_id> \
  --field decision_date_bs --value "२०८०।०५।१२"
```

---

## Known Limitations
1. **NKP PDF Hosting & Issue Length:** Links on `nkp.gov.np/nkppdf` (`nkp.gov.np//publication/materials/*.pdf`) currently return HTTP 404 and resolve via `supremecourt.gov.np/publication/materials/*.pdf`, and NKP portals use an F5 WAF that rejects minimal non-browser `User-Agent` headers. Additionally, published PDFs are full monthly volumes (170–212 pages) with Kantipur/Preeti legacy-font mojibake in their text layer; `find_first_verdict_page()` skips the front-matter/TOC and `OCR_MAX_PAGES` bounds free-tier Gemini OCR per run.
2. **Gemini API Key Required for Live OCR & Dense Indexing:** Without `GEMINI_API_KEY`, Gemini OCR (`L1–L3`) and Gemini embeddings are skipped, causing scanned/mojibake PDFs to fall through to Tesseract (`L4`) or the HITL quarantine queue (`L5`).
3. **Embedding Dimension Coupling:** `HashMockEmbedder` (128-dim, for offline tests) and `gemini-embedding-001` use different vector dimensions; do not mix them in the same Qdrant collection.

