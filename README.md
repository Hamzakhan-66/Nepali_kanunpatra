# Nepali Legal RAG — Nepal Kanoon Patrika (NKP) Verdicts

End-to-end ingestion, resilient Gemini VLM + Tesseract OCR, Bikram Sambat validation, Human-in-the-Loop (HITL) remediation, `प्रकरण`-aligned chunking, hybrid BM25 + Qdrant RRF search, and a unified **Chatbot & Observability Web Console** for Supreme Court of Nepal verdicts ([nkp.gov.np](https://nkp.gov.np/nkppdf)).

---

## Key Capabilities

- **Resilient NKP Scraper (`src/legal_rag/scraper/nkp_scraper.py`):** Scrapes `https://nkp.gov.np/nkppdf` (with `/bulletin` and `supremecourt.gov.np/publication/materials/*.pdf` mirror fallback on HTTP 404), deduplicates by SHA-256, and falls back gracefully to local PDFs in `data/raw/`.
- **Legacy-Font Rejection & 5-Level OCR Ladder (`src/legal_rag/extraction/`):** Detects and rejects Preeti/Kantipur legacy-font mojibake text layers (`legacy_font_mojibake_ratio > 0.02`), skips front-matter/TOC pages on full NKP volumes (`find_first_verdict_page`), rasterizes at 220 DPI, and executes `L1 (Gemini full page) → L2 (layout prompt + BLOCK_NONE) → L3 (3 horizontal strips with 5% overlap + stitch dedupe) → L4 (Tesseract nep+hin) → L5 (HITL queue)` with per-page JSON caching.
- **Free-Tier Gemini Resilience (`src/legal_rag/gemini_client.py`):** Thread-safe RPM rate limiter, `45s` HTTP timeout, exponential backoff + jitter on transient `429/503/504` errors, fast-fail + rotation to `GEMINI_FALLBACK_MODEL` on daily quota limits, and persistent token accounting in `data/usage.json`.
- **Deterministic Normalization & Hybrid Parsing (`src/legal_rag/parsing/`):** Unicode NFC normalization, `०-९` ↔ `0-9` digit mapping, numeric-context `O/o/l/I` repair, regex metadata extraction, `तथ्य खण्ड` / `ठहर खण्ड` splitting, monotonic `प्रकरण` sequence parsing, statute/precedent citation extraction, and `>= 0.90` fuzzy-grounded LLM fallback.
- **21 Validation Rules, Quarantine Gate & HITL (`src/legal_rag/validation/`, `src/legal_rag/remediation/`):** Validates Bikram Sambat calendar dates (`BS_MONTH_DAYS`), cross-field consistency (`CASE_NO_YEAR_MISMATCH`, `BENCH_COUNT_MISMATCH`), and structural completeness. Quarantines failing documents from search until resolved via the HITL CLI or Web UI.
- **`प्रकरण`-Level Chunking & Hybrid RRF Retrieval (`src/legal_rag/chunking/`, `indexing/`, `retrieval/`):** Emits deterministic `uuid5` chunks (`header`, `facts`, and per-`प्रकरण`), embeds with `gemini-embedding-001` (SQLite cached), indexes into Qdrant + Nepali-stopword-filtered BM25 (`bm25.pkl`), expands colloquial queries via `glossary.json` + Gemini (`query_rewrite_v1.md`), and fuses rankings with Reciprocal Rank Fusion (`k=60`).
- **Act ↔ Niyamawali Linking Prototype (`src/legal_rag/linking/act_niyamawali.py`):** Links Acts (`ऐन`) to Rules (`नियमावली`) via enabling-clause regexes, normalized base matching, and char n-gram TF-IDF (`data/act_rule_links.json`).
- **Unified Chatbot & API Console (`src/legal_rag/api/`):** Single-page web UI at `/` combining grounded Nepali RAG chat, hybrid search filters, verdict & error tables, Act ↔ Rule links, interactive HITL resolution, and Prometheus metrics.

---

## Architecture Overview

```mermaid
flowchart TD
    A["NKP Portal / Local PDFs (data/raw/)"] --> B["Scraper & PyMuPDF Check (skip TOC, reject Kantipur mojibake)"]
    B --> C["Per-Page OCR Ladder: L1 -> L2 -> L3 Strips -> L4 Tesseract -> L5 HITL"]
    C --> D["NFC Normalization + Deterministic Regex + Grounded LLM Fallback"]
    D --> E{"21 Validation Rules & Quarantine Gate"}
    E -- "needs_review / failed" --> F["data/review_queue/ (HITL CLI & Web UI)"]
    F -- "resolve & re-index" --> G
    E -- "passed / passed_with_warnings" --> G["प्रकरण Chunker (deterministic uuid5)"]
    G --> H["Gemini Embeddings (SQLite cache) -> Qdrant"]
    G --> I["Nepali Tokenizer -> BM25 (bm25.pkl)"]
    H --> J["Hybrid RRF (k=60) + Glossary/LLM Query Rewrite"]
    I --> J
    J --> K["FastAPI Chatbot UI (/) & Search API (/api/v1/verdicts/*)"]
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language & Runtime | Python 3.11+ (`requirements.txt`, pinned) |
| LLM / VLM / Embeddings | `google-genai` SDK (`gemini-3.5-flash` / `gemini-3-flash-preview`, `gemini-embedding-001`) |
| PDF & OCR | PyMuPDF (`pymupdf`), Pillow, `pytesseract` (`nep+hin`) |
| Vector Store & Lexical Search | Qdrant (`qdrant-client`) + `rank-bm25` fused via RRF |
| API & UI | FastAPI, Pydantic v2, Uvicorn, Prometheus Client, Vanilla HTML/JS Chatbot UI |
| Containerization | Docker + Docker Compose (`qdrant`, `pipeline`, `api`) |

---

## Prerequisites

- **Docker & Docker Compose** (for one-command containerized deployment), **or**
- **Python 3.11+** (with `tesseract-ocr`, `tesseract-ocr-nep`, `tesseract-ocr-hin` for local `L4` fallback)
- **Google Gemini API Key** (free tier supported via Google AI Studio)

---

## Environment Variables (`.env`)

Copy `.env.example` to `.env` and set your API key (`.env` is gitignored and never committed):

```bash
cp .env.example .env
```

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | *(required for live OCR/embed)* | Google AI Studio API key |
| `GEMINI_MODEL` | `gemini-3.5-flash` | Primary Gemini VLM/LLM model |
| `GEMINI_FALLBACK_MODEL` | `gemini-3-flash-preview` | Automatic fallback when primary hits daily free-tier quota |
| `GEMINI_EMBED_MODEL` | `gemini-embedding-001` | Multilingual Nepali embedding model (`3072`-dim) |
| `GEMINI_RPM` | `8` | Free-tier requests-per-minute cap |
| `OCR_MAX_PAGES` | `8` | Max verdict pages per PDF per run (`0` = all pages) |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant server URL (`http://qdrant:6333` in Docker Compose) |
| `QDRANT_LOCAL_PATH` | `""` | Optional local disk Qdrant path (e.g. `data/qdrant_local`) for running without Docker |
| `QDRANT_COLLECTION` | `verdict_chunks` | Qdrant collection name |
| `DATA_DIR` | `data` | Data directory (`/app/data` in Docker Compose) |

---

## Quick Start

### Option 1: Single-Command Docker Startup (Recommended)

Clone the repository and start the entire stack (**Qdrant + Ingestion Pipeline + Chatbot & API**) in **one command**:

```bash
git clone https://github.com/Hamzakhan-66/Nepali_kanunpatra.git
cd Nepali_kanunpatra

# With your Gemini API key (recommended for live Gemini embeddings & chat synthesis):
GEMINI_API_KEY="your_gemini_api_key" docker compose up --build
```

Or copy `.env.example` to `.env` once (`cp .env.example .env`), add `GEMINI_API_KEY=...`, and run:

```bash
docker compose up --build
```

> **Works even without `.env`:** `docker-compose.yml` safely defaults environment variables if `.env` is absent and falls back to offline mock embeddings + BM25 lexical search when `GEMINI_API_KEY` is empty.

#### Single-Container Alternative (`docker run`, no Compose needed)

You can also build and run everything inside a **single container** (using embedded Qdrant storage automatically via `scripts/docker_entrypoint.sh`):

```bash
docker build -t nepali-legal-rag . && docker run --rm -p 8000:8000 -e GEMINI_API_KEY="your_gemini_api_key" nepali-legal-rag
```

Once running, open:
- **Chatbot & Observability Console:** http://localhost:8000/
- **Swagger OpenAPI Docs:** http://localhost:8000/docs
- **Health Check:** http://localhost:8000/health

### Option 2: Local Setup (Without Docker)

1. **Create virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Run the pipeline (if not using pre-processed `data/`):**
   ```bat
   :: Windows Command Prompt (cmd.exe)
   set PYTHONPATH=src&& set QDRANT_LOCAL_PATH=data/qdrant_local&& .venv\Scripts\python.exe -m legal_rag.pipeline run --all --max-pages 12
   ```

3. **Start the Chatbot & API server (single command):**
   - **Windows Command Prompt (`cmd.exe`):**
     ```bat
     set PYTHONPATH=src&& set QDRANT_LOCAL_PATH=data/qdrant_local&& .venv\Scripts\python.exe -m uvicorn legal_rag.api.main:app --host 0.0.0.0 --port 8000
     ```
   - **PowerShell:**
     ```powershell
     $env:PYTHONPATH="src"; $env:QDRANT_LOCAL_PATH="data/qdrant_local"; .\.venv\Scripts\python.exe -m uvicorn legal_rag.api.main:app --host 0.0.0.0 --port 8000
     ```
   - **Linux / macOS:**
     ```bash
     PYTHONPATH=src QDRANT_LOCAL_PATH=data/qdrant_local .venv/bin/python -m uvicorn legal_rag.api.main:app --host 0.0.0.0 --port 8000
     ```

4. **Open in browser:**
   - **Chatbot & Console UI:** http://localhost:8000/
   - **Swagger OpenAPI Docs:** http://localhost:8000/docs

---

## Running Individual Steps

```bash
export PYTHONPATH=src   # Windows cmd: set PYTHONPATH=src

# 1. Scrape >= 2 NKP PDFs into data/raw/
python -m legal_rag.scraper.nkp_scraper

# 2. Run ingestion + OCR + parse + validate + chunk + index
python -m legal_rag.pipeline run --all --max-pages 12

# 3. Run synthetic fault-injection demo (writes data/ingestion_error_log.demo.json)
python -m legal_rag.validation.demo_faults

# 4. Run full unit & smoke test suite
pytest -v
```

---

## Web UI & API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | `GET` | Interactive Chatbot & API Observability Console |
| `/docs` | `GET` | Swagger OpenAPI documentation |
| `/health` | `GET` | Qdrant, BM25, and processed document health status |
| `/metrics` | `GET` | Prometheus metrics (`legal_rag_search_requests_total`, latency histogram) |
| `/api/v1/verdicts/chat` | `POST` | Grounded Nepali RAG chatbot response + `प्रकरण` citations |
| `/api/v1/verdicts/search` | `POST` | Hybrid BM25 + dense RRF search with BS metadata filters |
| `/api/v1/verdicts` | `GET` | List processed NKP verdicts, confidence scores, and statuses |
| `/api/v1/errors` | `GET` | Structured ingestion validation error log |
| `/api/v1/links` | `GET` | Prototype Act ↔ Niyamawali links |
| `/api/v1/review-queue` | `GET` | List documents in the HITL review queue |
| `/api/v1/review-queue/{doc_id}` | `GET` | Inspect flagged items & OCR snippets for a document |
| `/api/v1/review-queue/{doc_id}/resolve` | `POST` | Patch field, revalidate, log to `corrections.jsonl`, and re-index |

### Sample API Requests

```bash
# Health check
curl -sS http://localhost:8000/health | python -m json.tool

# Hybrid search with Bikram Sambat metadata filters
curl -sS -X POST http://localhost:8000/api/v1/verdicts/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "अंश चलन् र विवाह प्रमाण सम्बन्धी मुद्दामा प्रमाण ऐनको व्यवस्था के छ?",
    "top_k": 5,
    "filters": {"year_bs": "2081", "bench_type": "पूर्ण इजलास"},
    "use_hybrid": true
  }' | python -m json.tool

# Grounded Chatbot Q&A
curl -sS -X POST http://localhost:8000/api/v1/verdicts/chat \
  -H "Content-Type: application/json" \
  -d '{
    "query": "अन्तरिम आदेश र कर्मचारी बढुवा विवाद",
    "top_k": 5,
    "use_hybrid": true
  }' | python -m json.tool
```

See also [examples/search_requests.sh](examples/search_requests.sh) and [scripts/run_demo.sh](scripts/run_demo.sh).

---

## HITL Review Queue CLI

```bash
# List queued documents
PYTHONPATH=src python -m legal_rag.remediation.review list

# Inspect errors & OCR text for a document
PYTHONPATH=src python -m legal_rag.remediation.review show <doc_id>

# Patch a field, revalidate, append to data/corrections.jsonl, and re-index that document
PYTHONPATH=src python -m legal_rag.remediation.review resolve <doc_id> \
  --field decision_date_bs --value "२०८१।०९।०४"
```

---

## Project Structure & Output Locations

```text
├── Dockerfile / docker-compose.yml / requirements.txt / .env.example
├── AGENTS.md                       # Coding-agent engineering policies
├── ARCHITECTURE.md                 # Production monitoring, HITL, scaling & linking design
├── prompts/                        # Versioned OCR, extraction & query-rewrite prompts + CHANGELOG.md
├── docs/
│   ├── ai-usage.md                 # Models used, token accounting, hand-verified changes
│   └── ai-failures.md              # Real observed build failures & commit fixes
├── data/
│   ├── raw/                        # Downloaded NKP PDFs (102994.pdf, 104566.pdf) + manifest.json
│   ├── ocr/<doc_id>/               # Per-page raw Gemini/Tesseract JSONs + full.txt
│   ├── processed/<doc_id>.json     # Structured metadata, प्रकरण paragraphs, citations & chunks
│   ├── review_queue/               # HITL items awaiting human patch
│   ├── ingestion_error_log.json    # Real validation errors log
│   ├── ingestion_error_log.demo.json # Fault-injection demonstration log
│   ├── act_rule_links.json         # Act <-> Niyamawali links
│   └── usage.json                  # Gemini API token & error telemetry
├── src/legal_rag/                  # Application source package
├── tests/                          # 32 pytest unit & smoke tests
├── scripts/run_demo.sh
└── examples/search_requests.sh
```

---

## Performance & Caching

Latency optimizations across the Gemini VLM/LLM pipeline and retrieval engine (`docs/perf-before.md` → `docs/perf-after.md`):

- **Zero Thinking & Fast Rewrite Model (`gemini_client.py`):** `GEMINI_THINKING_BUDGET=0` disables hidden reasoning tokens on OCR, JSON extraction, and rewrite calls; `GEMINI_FAST_MODEL` (`gemini-3.1-flash-lite`) handles rewrite and gap-filling.
- **LLM Off the Hot Search Path (`query_rewrite.py`, `hybrid.py`):** Glossary hits and precise legal queries (containing statutory terms like `ऐन`, `दफा`, `मुद्दा`, `रिट`) bypass Gemini completely. When LLM rewrite runs, it executes concurrently with original-query retrieval bounded by `REWRITE_TIMEOUT_S=2.0`, with memory `TTLCache` + `data/rewrite_cache.sqlite`.
- **Single-Trip Indexes & Caching (`embedder.py`, `qdrant_store.py`, `bm25.py`, `prakaran_chunker.py`):** In-memory query embedding `TTLCache` + `data/embed_cache.sqlite`, concurrent dense + BM25 search via thread pool, numpy boolean mask pre-filtering, `parties` + `facts_snippet` stored in chunk payloads (no parent JSON disk reads), Qdrant `prefer_grpc=True` + `hnsw_ef=64` + `with_vectors=False`, and 5-minute API response `TTLCache` + `GZipMiddleware`.
- **Incremental Fast Ingestion (`pipeline.py`, `ocr_gemini.py`):** 180 DPI grayscale JPEG rendering, text-layer bypass when valid, SHA-256 page OCR cache (`data/ocr_cache/`), bounded concurrent OCR (`OCR_CONCURRENCY=4`), fail-fast `RECITATION → L3 strips`, and `data/.pipeline_state.json` incremental skip.

| Benchmark (`scripts/benchmark.py`, 10 queries × 5 repeats) | Before | After |
|---|---|---|
| Search `total` stage latency (`p50` / `p95` / mean) | 15025.97 ms / 29925.74 ms / 16814.77 ms | **0.09 ms / 6.96 ms / 1.13 ms** |
| End-to-end HTTP `http_ms` (`p50` / `p95` / mean) | 15027.70 ms / 29927.64 ms / 16816.83 ms | **6.04 ms / 13.14 ms / 6.74 ms** |

---

## Running Tests

```bash
PYTHONPATH=src pytest -v
```

All **32 unit & smoke tests** cover Devanagari normalization, Bikram Sambat calendar bounds, regex/monotonic `प्रकरण` parsing, LLM grounding verification, validation rules & injected faults, OCR fallback ladder & HITL patching, query-rewrite bypass/timeout & cache hits, incremental pipeline skip, RRF math, BM25 pre-filtering, Act ↔ Niyamawali linking, and FastAPI endpoints.

---

## Known Limitations

1. **NKP PDF Mirroring & Full-Volume Length:** Links on `nkp.gov.np/nkppdf` (`nkp.gov.np//publication/materials/*.pdf`) return HTTP 404 and resolve via `supremecourt.gov.np/publication/materials/*.pdf`, behind an F5 WAF requiring browser headers. Published PDFs are 172–196 page monthly volumes with Kantipur/Preeti legacy-font mojibake; `find_first_verdict_page()` skips front-matter/TOC and `OCR_MAX_PAGES` bounds free-tier OCR per run.
2. **Free-Tier Daily Quota:** Google AI Studio free tier enforces 20 requests/day per model (`gemini-3.5-flash` / `gemini-3-flash-preview`), mitigated via OCR page caching and automatic fallback model rotation.
3. **Embedding Dimension Coupling:** `HashMockEmbedder` (128-dim, used only in offline tests) and `gemini-embedding-001` (3072-dim) have different vector dimensions and must not share the same Qdrant collection.
