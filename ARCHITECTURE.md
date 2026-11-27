# Architecture & Production Engineering Design — Nepali Legal RAG (NKP Verdicts)

This document describes the architecture of the Nepali Legal RAG system for Nepal Kanoon Patrika (NKP) Supreme Court verdicts, explicitly distinguishing between what is **implemented** in this repository and what is **designed** for production scale.

---

## 1. Error Detection, Monitoring & Remediation

### 1.1 Deterministic Validation & Confidence Scoring (Implemented)
Every extracted verdict runs through the deterministic rule registry in `src/legal_rag/validation/rules.py` before entering the search index:
- **OCR rules:** `OCR_RECITATION` (high — any page terminating in `RECITATION`, `SAFETY`, `MAX_TOKENS`, `OTHER`, or `L5`), `OCR_EMPTY_PAGE` (high — `< 30` chars), `OCR_LOW_DEVANAGARI` (medium — Devanagari ratio `< 0.45`), `OCR_REPETITION_LOOP` (medium — repeated line or 5-gram loops).
- **Numeric & Calendar rules:** `DATE_INVALID_BS` (high — BS year outside `1990–2100`, month outside `1–12`, or day exceeding exact BS month lengths in `BS_MONTH_DAYS`), `DATE_FUTURE` (high), `CASE_NO_MALFORMED` (high), `CASE_NO_YEAR_MISMATCH` (medium — filing year > decision year), `DIGIT_MIXED_SCRIPT` (low — tokens mixing `०-९` and `0-9`).
- **Metadata & Structural rules:** `DATE_MISSING` (high), `JUDGES_MISSING` (medium), `BENCH_COUNT_MISMATCH` (medium — `एकल` expects 1, `संयुक्त` expects ≥2, `पूर्ण` expects ≥3), `PARTIES_MISSING` (medium), `FACTS_MISSING` (high), `HOLDING_MISSING` (high), `PARAGRAPH_NONE` (high), `PARAGRAPH_GAP` (medium), `PARAGRAPH_DUPLICATE` (medium), `PAGE_COUNT_MISMATCH` (medium), `LLM_NOT_GROUNDED` (high).

Each document receives a clamped `[0.0, 1.0]` **confidence score** combining the fraction of pages resolved cleanly at `L1`/`TEXT_LAYER`, paragraph extraction completeness, and severity-weighted penalties (`high = -0.25`, `medium = -0.10`, `low = -0.03`):
- `>= 0.85` → `passed`
- `0.60 – 0.85` → `passed_with_warnings`
- `< 0.60` → `needs_review`
- Any unrecoverable `high`-severity error → `failed`

**Quarantine gate (Implemented):** Only `passed` and `passed_with_warnings` documents are embedded into Qdrant and indexed into BM25 (`src/legal_rag/pipeline.py`). Documents in `needs_review` or `failed` are quarantined in `data/review_queue/<doc_id>.json` and logged in `data/ingestion_error_log.json`.

### 1.2 Monitoring, Persistence & Drift Alerting (Partially Implemented / Production Design)
- **Implemented:** API request and latency metrics are exposed at `GET /metrics` via `prometheus_client` (`legal_rag_search_requests_total`, `legal_rag_search_latency_seconds`), and Gemini token/error accounting is persisted to `data/usage.json`.
- **Production Persistence Schema (Designed):** Replace flat JSON logs with PostgreSQL tables:
  - `documents(doc_id PK, source_url, sha256, page_count, confidence, status, prompt_version, schema_version, updated_at)`
  - `pages(doc_id FK, page_num, ocr_level, finish_reason, devanagari_ratio, image_uri, raw_response_uri)`
  - `errors(error_id PK, doc_id FK, rule_id, error_type, severity, page, fields_json, expected, found, remediation_status, detected_at)`
  - `reviews(review_id PK, doc_id FK, error_id FK, reviewer, field, original_val, corrected_val, resolved_at)`
- **Prometheus & Grafana Alerts (Designed):** Export per-batch gauges/counters for `ocr_pages_total{level=L1..L5}`, `validation_errors_total{rule_id,severity}`, `gemini_recitation_rate`, `doc_confidence_mean`, and `review_queue_depth` / `review_queue_oldest_age_seconds`. Alert rules:
  1. `gemini_recitation_rate > 0.08` over 15m (often triggered after a prompt edit or PDF batch change) → page on-call & automatically fall back to `L3` strip OCR.
  2. `review_queue_depth > 50` or oldest unresolved item `> 24h` → notify legal ops.
  3. `doc_confidence_mean` drops `> 0.10` vs rolling 7-day baseline → halt automatic index promotion.

### 1.3 Reviewer Dashboard & Closed-Loop HITL (CLI Implemented / UI Designed)
- **Implemented CLI (`src/legal_rag/remediation/review.py`):**
  1. `list` / `show <doc_id>` surfaces queued items with `image_path`, `ocr_text` snippet, `expected`, and `found`.
  2. `resolve <doc_id> --field <field> --value <value>` patches `data/processed/<doc_id>.json`, re-runs validation, updates `data/ingestion_error_log.json`, re-chunks and upserts only that document's deterministic `uuid5` chunks into Qdrant + rebuilds BM25, and appends `{original, corrected, field, rule_id}` to `data/corrections.jsonl`.
- **Reviewer Dashboard UI (Designed):** Web UI displaying: (a) document queue sorted by ascending confidence; (b) side-by-side PNG page viewer vs OCR text with failing rule spans highlighted; (c) diff view comparing `L1` vs `L3` vs `L4` outputs and prompt versions (`ocr_page_v1` vs `v2`); (d) one-click field patch & re-ingest trigger; (e) error heatmap grouped by `rule_id × year_bs × bench_type`.
- **Feedback Loop (Designed):** Periodically mine `data/corrections.jsonl` to add new regex variants in `metadata.py`, curate few-shot examples for `structure_extract`, and grow a golden regression benchmark to measure extraction F1 before/after every prompt change.

---

## 2. Recitation Mitigation & Numeric Precision

### 2.1 Mitigating Gemini `RECITATION` & OCR Failures (Implemented)
Whole-PDF VLM calls frequently trigger `RECITATION` filters or truncate long verdicts. The extraction layer (`src/legal_rag/extraction/ocr_gemini.py`) never sends a whole PDF:
1. **Text-layer sanity gate (`pdf_pages.py`):** During testing on real NKP PDFs (`102994.pdf`, `104566.pdf`), PyMuPDF extracted Kantipur/Preeti legacy-font mojibake (`सवō¸च अदालत`, `पाि±क ÿकाशन`) that mixed Devanagari and Latin-Extended codepoints (`\u00A1-\u024F`). `is_text_layer_usable()` rejects any page with `legacy_font_mojibake_ratio > 0.02`, `garbage_ratio > 0.05`, or `devanagari_ratio < 0.55`, routing it cleanly to image OCR.
2. **Five-level OCR Fallback Ladder:**
   - `L1`: Full-page 220 DPI PNG + `prompts/ocr_page_v1.md` at `temperature=0.0`.
   - `L2`: Alternate layout-faithful prompt (`prompts/ocr_page_v2.md`) + `BLOCK_NONE` safety settings.
   - `L3`: 3 horizontal strips with 5% vertical overlap, OCR'd independently and stitched with line-level overlap deduplication (`stitch_strip_texts`). Breaking a dense page into smaller visual regions reliably avoids `RECITATION` and `MAX_TOKENS` blocks.
   - `L4`: Tesseract `nep+hin` (`ocr_tesseract.py`).
   - `L5`: Marks page `needs_review` and enqueues for HITL.

### 2.2 Numeric & Calendar Precision (Implemented + Designed)
- **Deterministic normalization (`normalize.py`):** `०-९` ↔ `0-9` via explicit translation maps; `O/o→0` and `l/I→1` repair is restricted strictly to numeric-pattern tokens (`NUMERIC_CONFUSION_TOKEN_RE`), leaving English words and Devanagari `ङ`/`ड` untouched.
- **BS Calendar & Cross-Field Consistency (`bs_date.py`, `rules.py`):** Exact day-count lookup table (`BS_MONTH_DAYS`) for BS 2070–2083, approximate BS→AD future check, case-number year `<=` decision year check (`CASE_NO_YEAR_MISMATCH`), and judge-count vs bench-type consistency.
- **Anti-hallucination LLM Guard (`llm_assist.py`):** LLM metadata assist only runs for fields still missing after regex and requires every returned value to pass `>= 0.90` fuzzy substring verification against the OCR text; ungrounded outputs are discarded and trigger `LLM_NOT_GROUNDED`.
- **Double-Read Verification (Designed):** For high-stakes fields (decision date, case number, fine/sentence amounts), run two independent OCR passes (e.g., Gemini `L1` + `L3` header crop or Gemini + Tesseract `nep`) and auto-accept only on exact normalized agreement, otherwise route to HITL.

---

## 3. Act ↔ Niyamawali Linking

### 3.1 Implemented Light Prototype (`src/legal_rag/linking/act_niyamawali.py`)
Links statutory Acts (`ऐन` / `संहिता`) to their implementing Rules (`नियमावली`) across seeded Nepali statutes and citations extracted from processed verdicts, writing `data/act_rule_links.json`:
1. **Structural Enabling-Clause Signal:** Regex `ENABLING_CLAUSE_RE` inspects rule preambles for `"<Act Name> को दफा <X> बमोजिम / ले दिएको अधिकार प्रयोग गरी"` (score `0.98`).
2. **Exact Normalized Base Match:** Strips `ऐन/संहिता/नियमावली/नियमाली`, 4-digit BS years, and punctuation (`normalize_statute_base`) so `"श्रम ऐन, २०७४"` matches `"श्रम नियमावली, २०७५"` (score `0.95`).
3. **Fuzzy Char N-Gram TF-IDF:** Pure-Python 2–4 character n-gram TF-IDF cosine similarity catches spelling/honorific variants; pairs scoring between `0.65` and `0.72` are marked `needs_hitl_confirm`.

### 3.2 Production Graph & Query Expansion (Designed)
- **Semantic + LLM Adjudication:** Embed Act titles/preambles alongside Niyamawali enabling sections; route borderline cosine matches (`0.60–0.80`) to a structured LLM adjudication check.
- **Graph Persistence & Query-Time Expansion:** Store confirmed edges `{act_id, rules_id, method, score, evidence_span, status}` in Postgres/Neo4j. At search time, when a query or filter specifies an Act (e.g., `श्रम ऐन, २०७४`), expand `referenced_acts` / `referenced_rules` filters bidirectionally to retrieve both statutory and regulatory interpretations.

---

## 4. Granular Indexing & Vague-Query Resolution

### 4.1 `प्रकरण`-Aligned Chunking & Parent Context (Implemented)
- `src/legal_rag/parsing/sections.py` splits verdicts into `तथ्य` (facts) and `ठहर` (holding) and detects numbered paragraphs (`प्रकरण`) using **monotonic sequence enforcement** (`current_no < num <= current_no + 5`), preventing inline section citations (e.g. `१५१.`) or BS years from fragmenting paragraphs.
- `src/legal_rag/chunking/prakaran_chunker.py` emits:
  - One `header` chunk (case numbers, court, bench, judges, parties, cited statutes/precedents).
  - One or more `facts` chunks.
  - One chunk per `प्रकरण` (merging `< 120` chars with the next; splitting `> 2500` chars only on sentence boundaries `।` with `sub_idx`).
- Chunks receive deterministic `uuid5` IDs (`doc_id:kind:para_no:sub_idx`) for idempotent Qdrant upserts and are prefixed at embedding time with `[{case_type} {case_no} | {decision_date} | {bench_type}] प्रकरण {n}:` while keeping clean raw text for display.
- **Embedder Choice:** Default `GeminiEmbedder` (`gemini-embedding-001`) supports Devanagari/Nepali natively on the free tier with SQLite caching (`data/embed_cache.sqlite`) and `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` task types. Behind `BaseEmbedder`, **`BAAI/bge-m3`** is the recommended self-hosted drop-in alternative (dense + sparse lexical weights in one model) when data residency or quota independence is required.

### 4.2 Hybrid Retrieval & Vague-Query Pipeline (Implemented + Designed)
- **Vague-Query Resolution (`query_rewrite.py`):** Combines deterministic lay-phrase lookup (`glossary.json`, 32 Nepali legal mappings such as `"जग्गा हडप"` → `लिखत बदर, हक कायम`, `"कसैले मलाई ठगी गर्‍यो"` → `ठगी, मुलुकी अपराध संहिता`) with cached Gemini query expansion (`prompts/query_rewrite_v1.md`) and graceful glossary-only fallback.
- **Hybrid RRF (`hybrid.py`):** Runs both the original and expanded queries through Qdrant dense search (with payload filters on `year_bs`, `bench_type`, `case_type`, `referenced_acts`, `kind`) and pre-filtered `BM25Okapi` (with Nepali stopword removal), fusing with RRF (`k=60`) and capping `max_chunks_per_doc=3` for result diversity. Each hit attaches `relevant_facts` and parent `case` metadata.
- **Production Enhancements (Designed):** Neighbor `±1 प्रकरण` window expansion at display time, a curated concept→Act inverted index, and a lightweight query-intent classifier (`factual_precedent` vs `procedural_rule` vs `statutory_interpretation`) to adjust dense vs BM25 RRF weights dynamically.

---

## 5. Production Scaling & Operations (Designed)

```
[Prefect / Cron Scheduler]
        │  discover new NKP issues (ETag / SHA-256 dedupe)
        ▼
[Object Storage: S3 / MinIO] ◄── raw PDFs + rasterized page PNGs + raw VLM JSON
        │
        ▼  enqueue idempotent tasks
[Redis / SQS + Celery Workers]
   ├─ ocr_worker (rate-limit-aware Gemini token-bucket pool across keys/regions)
   ├─ parse_validate_worker (deterministic parsers + rule registry → Postgres)
   └─ embed_index_worker (only `passed*` docs; dead-letter queue on poison docs)
        │
        ▼
[Qdrant Cluster (blue/green collection alias)] + [BM25 / OpenSearch] + [FastAPI Replicas]
```

- **Idempotency & Rate-Limit Pool:** Workers key tasks by `(doc_id, stage, schema_version)`. A centralized Redis token-bucket coordinates `GEMINI_RPM` across workers, routing exhausted or repeated failures to a Dead-Letter Queue (DLQ).
- **Freshness SLO & Blue/Green Reindex:** Target SLO: *new NKP issues published on `nkp.gov.np` ingested and searchable within 24 hours*, tracked via worker heartbeats and crawl-lag alerts. When chunking logic or embedding models change, index into `verdict_chunks_v2` in the background and atomically swap the Qdrant collection alias `verdict_chunks` with zero search downtime.

---

## 6. Performance Engineering (Implemented)

- **Instrumentation (`src/legal_rag/utils/timing.py`, `api/main.py`):** `@timed` / `timed_stage` record per-stage latencies (`rewrite`, `embed_query`, `dense`, `bm25`, `rrf`, `parent_context`, `total`) exposed via `debug=true`, while ASGI middleware attaches `X-Process-Time-ms`.
- **Latency & Caching Stack:**
  1. **Zero thinking overhead:** `gen_config(kind=...)` sets `ThinkingConfig(thinking_budget=0)` and task-tight `max_output_tokens`, using `GEMINI_FAST_MODEL` for rewrite/extraction.
  2. **Deterministic rewrite bypass + bounded parallel execution:** `is_vague()` + glossary lookup skip LLM calls on statutory queries; remaining vague queries execute rewrite concurrently with initial retrieval under `REWRITE_TIMEOUT_S=2.0`, falling back to original-query results on timeout.
  3. **Multi-tier caching & single-round-trip context:** Memory `TTLCache` + SQLite caches for rewrites and embeddings (`embed_cache.sqlite`), 5-minute API response `TTLCache`, numpy boolean mask filtering for BM25, Qdrant selective payload projection + `hnsw_ef=64`, and embedded `parties`/`facts_snippet` chunk payloads.
  4. **Measured Impact (`docs/perf-before.md` → `docs/perf-after.md`):** On the 50-request golden benchmark (10 queries × 5 repeats), API HTTP `p50` dropped from `15027.70 ms` to **`6.04 ms`** (`p95`: `29927.64 ms` → **`13.14 ms`**) with unchanged top-3 precision citations.
