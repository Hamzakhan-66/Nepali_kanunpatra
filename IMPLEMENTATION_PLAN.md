# IMPLEMENTATION_PLAN.md — Nepali Legal RAG (NKP Verdicts)

> **For the coding agent (Antigravity):** Build this repo phase by phase. After each phase: run it, fix it, then make a **git commit** with an honest message (include failed attempts, e.g. `fix: Gemini RECITATION on page 3, switched to strip splitting`). Never squash. Never fabricate logs, token counts, or failure entries — every entry in `docs/` must come from something that actually happened while building.

---

## 0. Ground rules

1. **Language:** Python 3.11+. Package manager: `requirements.txt` (pinned).
2. **LLM/VLM:** Google Gemini free tier only (`google-genai` SDK). Model names come from env vars, never hard-coded:
   - `GEMINI_MODEL` (default `gemini-2.5-flash`; set to whichever Gemini model you are using — check current names in Google AI Studio docs)
   - `GEMINI_EMBED_MODEL` (default `gemini-embedding-001`)
   - `GEMINI_API_KEY`
3. **Deterministic over LLM:** dates, case numbers, section numbers, paragraph (प्रकरण) boundaries, validation, and chunk IDs MUST be handled by code. The LLM only does OCR text transcription and fuzzy structure hints, and its output is always validated.
4. **Free-tier limits:** wrap every Gemini call with retry + exponential backoff + jitter (handle 429/503), a rate limiter (e.g. 5–10 RPM configurable), and a token/cost counter written to `data/usage.json` (needed for `docs/ai-usage.md`).
5. **Everything runs in Docker:** `docker compose up --build` must run scrape → OCR → parse → validate → chunk → embed → index → serve API.
6. **Network caveat:** if `nkp.gov.np` is unreachable/blocked from the container, the scraper must fail gracefully, log it, and accept PDFs manually placed in `data/raw/`. Commit the 2 downloaded PDFs.
7. Devanagari text: always `unicodedata.normalize("NFC", ...)`; open files with `encoding="utf-8"`; JSON dumps with `ensure_ascii=False`.

---

## 1. Repository layout

```
legal-rag/
├── AGENTS.md                     # real agent config (see §11)
├── README.md
├── ARCHITECTURE.md
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── .gitignore
├── docs/
│   ├── ai-usage.md
│   ├── ai-failures.md
│   └── agent-session-excerpt.md  (optional)
├── prompts/
│   ├── ocr_page_v1.md  ocr_page_v2.md  ...
│   ├── structure_extract_v1.md ...
│   ├── query_rewrite_v1.md
│   └── CHANGELOG.md              # what changed between iterations & why
├── data/
│   ├── raw/                      # the 2+ NKP PDFs
│   ├── ocr/                      # per-page text + raw model responses
│   ├── processed/                # <doc_id>.json (structured + chunks)
│   ├── review_queue/             # HITL items
│   ├── ingestion_error_log.json
│   └── usage.json
├── src/legal_rag/
│   ├── config.py
│   ├── logging_setup.py
│   ├── gemini_client.py          # retry, rate limit, usage accounting
│   ├── scraper/nkp_scraper.py
│   ├── extraction/
│   │   ├── pdf_pages.py          # PyMuPDF rasterization + text-layer check
│   │   ├── ocr_gemini.py         # resilient OCR with fallback ladder
│   │   ├── ocr_tesseract.py      # fallback engine (nep)
│   │   └── normalize.py          # digit/Unicode normalization
│   ├── parsing/
│   │   ├── metadata.py           # regex metadata
│   │   ├── sections.py           # facts / holding / paragraph split
│   │   ├── citations.py          # acts, sections, precedents (नजिर)
│   │   └── llm_assist.py         # constrained LLM fallback
│   ├── validation/
│   │   ├── bs_date.py
│   │   ├── rules.py              # rule registry
│   │   └── error_log.py
│   ├── remediation/
│   │   ├── ladder.py             # fallback orchestration
│   │   └── review_queue.py       # HITL
│   ├── chunking/prakaran_chunker.py
│   ├── indexing/
│   │   ├── embedder.py
│   │   ├── qdrant_store.py
│   │   └── bm25.py
│   ├── retrieval/
│   │   ├── hybrid.py             # BM25 + dense + RRF
│   │   ├── query_rewrite.py      # vague → legal concepts
│   │   └── glossary.json         # lay term → legal term map
│   ├── linking/act_niyamawali.py # §9 (bonus / design-backed)
│   ├── api/main.py  api/schemas.py
│   └── pipeline.py               # CLI: python -m legal_rag.pipeline run
└── tests/
    ├── test_bs_date.py  test_normalize.py  test_chunker.py
    ├── test_validation.py  test_rrf.py  test_search_api.py
```

---

## 2. Docker

**`docker-compose.yml`** services:
- `qdrant` — `qdrant/qdrant`, volume `qdrant_data`, ports 6333.
- `pipeline` — builds from Dockerfile, `depends_on: qdrant`, runs `python -m legal_rag.pipeline run --all` once, mounts `./data`, reads `.env`. Exits 0 on success.
- `api` — same image, `depends_on: pipeline (service_completed_successfully)` + qdrant, runs `uvicorn legal_rag.api.main:app --host 0.0.0.0 --port 8000`, mounts `./data`. Healthcheck on `/health`.

**`Dockerfile`:** `python:3.11-slim`; apt install `tesseract-ocr tesseract-ocr-nep tesseract-ocr-hin libgl1`; pip install requirements; copy `src`; `PYTHONPATH=/app/src`.

**Acceptance:** `cp .env.example .env` → add key → `docker compose up --build` → `curl localhost:8000/health` returns ok and search works.

---

## 3. Phase 1 — Scraper, OCR & structure extraction

### 3.1 Scraper (`scraper/nkp_scraper.py`)
- Fetch `https://nkp.gov.np/nkppdf`, parse links to PDFs (`requests` + `BeautifulSoup`; if the page is JS-rendered, inspect XHR/network calls or fall back to a manually specified URL list in `config`).
- Download ≥2 distinct PDFs into `data/raw/`. Polite headers, timeout, retries, skip if already downloaded (SHA-256 check).
- `doc_id` = `nkp-<sha256[:12]>`; also store `source_url`, `downloaded_at`, `sha256`, `page_count`.

### 3.2 Page extraction (`extraction/pdf_pages.py`)
- Use PyMuPDF. For each page: try text layer; compute **Devanagari ratio** and **garbage ratio**. NKP PDFs often have legacy-font (Preeti-style) text layers that look like Latin gibberish → treat as unusable and go to OCR.
- Rasterize pages at 200–250 DPI to PNG for OCR.

### 3.3 Resilient Gemini OCR (`extraction/ocr_gemini.py`)
**Never send the whole PDF.** One page per request. For each page run the **fallback ladder** and stop at first success:

| Step | Strategy |
|---|---|
| L1 | Full-page image, prompt `ocr_page_v*`, temperature 0 |
| L2 | Same, but alternate prompt wording ("transcribe layout faithfully", no summarization) + `safety_settings` relaxed to BLOCK_NONE where permitted |
| L3 | Split page into 2–3 horizontal strips (with ~5% overlap), OCR each, stitch with overlap-dedupe |
| L4 | Tesseract `nep+hin` on the page image |
| L5 | Mark page `needs_review`, push to HITL queue |

A response is **failed** if any of: `finish_reason` in {RECITATION, SAFETY, MAX_TOKENS, OTHER}, empty/blank text, output length < 30% of expected (estimate from image/text-layer if present), Devanagari ratio < 0.5, or repeating n-gram loops (degenerate repetition). Save every raw response (+finish_reason) under `data/ocr/<doc_id>/page_<n>.<level>.json`.

### 3.4 Normalization (`extraction/normalize.py`) — deterministic
- Convert Devanagari digits ↔ ASCII via explicit maps (`०-९`); keep canonical form as ASCII digits in a `*_norm` field and original text in `*_raw`.
- Fix common OCR confusions in numeric context only (e.g. `O`/`o`→`०/0`, `l`/`I`→`१/1`, `ङ`/`ड` don't touch). Apply only inside tokens that match numeric patterns.
- Strip zero-width chars, normalize danda `।`, collapse whitespace; preserve line breaks (needed for paragraph parsing).

### 3.5 Hybrid structure parsing (`parsing/*`)
Regex/heuristics first, LLM only to fill gaps, LLM output validated against the source text.

Extract to this JSON schema (`data/processed/<doc_id>.json`):

```json
{
  "doc_id": "nkp-ab12cd34ef56",
  "source": {"url": "...", "pdf_path": "data/raw/....pdf", "sha256": "...", "page_count": 12},
  "metadata": {
    "case_type": "मुद्दा | रिट निवेदन | ...",
    "case_numbers": [{"raw": "०७९-WO-१२३४", "norm": "079-WO-1234"}],
    "decision_date_bs": {"raw": "२०८०।०५।१२।४", "year": 2080, "month": 5, "day": 12},
    "year_bs": "2080",
    "bench": {"judges": ["..."], "bench_type": "एकल इजलास | संयुक्त इजलास | पूर्ण इजलास"},
    "court": "सर्वोच्च अदालत"
  },
  "litigants": {"plaintiff_applicant": ["..."], "defendant_respondent": ["..."]},
  "content": {
    "facts": "तथ्य ...",
    "holding": "ठहर ...",
    "full_text_path": "data/ocr/<doc_id>/full.txt"
  },
  "paragraphs": [{"no": 1, "text": "...", "page_start": 3, "page_end": 3, "section": "holding"}],
  "citations": {
    "acts": [{"name": "मुलुकी अपराध (संहिता) ऐन, २०७४", "sections": ["१५१"]}],
    "rules": [{"name": "...नियमावली", "rule_no": "५"}],
    "precedents": [{"raw": "ने.का.प. २०६५, अङ्क ५, नि.नं. ७८९३"}]
  },
  "extraction": {
    "ocr_levels_used": {"1": "L1", "2": "L3"},
    "confidence": 0.0,
    "validation_status": "passed | passed_with_warnings | needs_review | failed"
  }
}
```

Parsing approach:
- **Metadata:** label-anchored regexes on the first page (`मुद्दा`, `फैसला मिति`, `इजलास`, `न्यायाधीश`, `वादी/निवेदक`, `प्रतिवादी/विपक्षी`, `सम्वत्`). Several patterns per field; first match wins; record which pattern matched.
- **Sections:** locate headings `तथ्य`, `ठहर`, `निर्णय`, `फैसला` with regex; split text by heading offsets.
- **Paragraph numbering (प्रकरण):** within holding, detect lines starting with `^\s*([०-९0-9]{1,3})[\.\)।]\s` — enforce **monotonic increasing sequence**; ignore numbers that break the sequence (likely section/date refs); note gaps.
- **LLM assist (`llm_assist.py`):** only when a field is missing after regex. Prompt gives the specific text span and requires JSON with **verbatim quotes**; code verifies each returned value is a substring (fuzzy ≥ 0.9) of the OCR text, else discards it (anti-hallucination).
- **Citations:** regex for `ऐन`, `दफा/धारा/नियम`, `नजिर/ने.का.प.` patterns; normalize digits.

---

## 4. Phase 2 — Error detection, observability & remediation

### 4.1 Validation rules (`validation/rules.py`)
Registry of rule functions → each returns zero or more `ErrorRecord`s. Run on every processed JSON.

| Rule ID | Type | Severity | Check |
|---|---|---|---|
| `OCR_RECITATION` | OCR | high | any page with RECITATION/SAFETY/OTHER finish_reason |
| `OCR_EMPTY_PAGE` | OCR | high | blank/very short page output |
| `OCR_LOW_DEVANAGARI` | OCR | medium | Devanagari ratio below threshold |
| `OCR_REPETITION_LOOP` | OCR | medium | degenerate repeated n-grams |
| `DATE_INVALID_BS` | Numeric | high | year outside 1990–2100 (configurable), month not 1–12, day not 1–32 (BS months have 29–32 days; use a lookup table where available) |
| `DATE_FUTURE` | Numeric | high | decision date after today (convert BS→AD approx. or compare against current BS year) |
| `DATE_MISSING` | Metadata | high | no decision date |
| `CASE_NO_MALFORMED` | Numeric | high | case no. doesn't match known patterns |
| `CASE_NO_YEAR_MISMATCH` | Numeric | medium | year inside case no. later than decision year |
| `DIGIT_MIXED_SCRIPT` | Numeric | low | token mixing Devanagari & Latin digits |
| `JUDGES_MISSING` / `BENCH_COUNT_MISMATCH` | Metadata | medium | no judges; bench type vs count mismatch (एकल=1, संयुक्त=2+) |
| `PARTIES_MISSING` | Metadata | medium | plaintiff or defendant empty |
| `FACTS_MISSING` | Structural | high | no तथ्य section or < N chars |
| `HOLDING_MISSING` | Structural | high | no ठहर/holding |
| `PARAGRAPH_NONE` | Structural | high | zero प्रकरण detected |
| `PARAGRAPH_GAP` | Structural | medium | non-contiguous numbering (e.g. 1,2,4) |
| `PARAGRAPH_DUPLICATE` | Structural | medium | repeated numbers |
| `CITATION_UNPARSEABLE` | Structural | low | citation pattern found but fields unparseable |
| `LLM_NOT_GROUNDED` | LLM | high | LLM-extracted value not found in source text |
| `PAGE_COUNT_MISMATCH` | Structural | medium | pages OCR'd ≠ PDF pages |

**Confidence score** per doc: weighted combination — fraction of pages at L1, validation penalties by severity (high −0.25, medium −0.10, low −0.03), paragraph coverage; clamp [0,1]. Status thresholds: `>=0.85 passed`, `0.6–0.85 passed_with_warnings`, `<0.6 needs_review`, any unrecoverable high-severity → `failed`.

### 4.2 Error log (`data/ingestion_error_log.json`)
```json
{
  "generated_at": "ISO-8601",
  "summary": {"documents": 2, "errors": 7, "by_severity": {"high": 1, "medium": 4, "low": 2}},
  "errors": [{
    "error_id": "uuid",
    "doc_id": "nkp-...",
    "rule_id": "PARAGRAPH_GAP",
    "error_type": "structural",
    "severity": "medium",
    "page": 5,
    "fields": ["paragraphs[3]"],
    "expected": "4",
    "found": "missing",
    "message": "...",
    "remediation": {"action": "retry_L3", "status": "resolved | pending | needs_human"},
    "detected_at": "ISO-8601"
  }]
}
```
The log must contain **real detected errors** from the 2 docs. If both docs are clean, additionally run a documented **fault-injection test** (`tests/` or `python -m legal_rag.validation.demo_faults`) that corrupts a copy (e.g. date `२०८०।१५।४०`, blank page, removed facts) and writes `data/ingestion_error_log.demo.json`; clearly label it as injected.

### 4.3 Remediation ladder (`remediation/ladder.py`)
Error → action map: OCR failures → next OCR level; structural failures → re-run parser with LLM assist / alternate prompt version; numeric failures → re-OCR the page strip containing the field, else queue; unresolved → `data/review_queue/<doc_id>.json` with raw page image path, OCR text, field, candidates, status. Max attempts per step configurable; every attempt is logged.

### 4.4 HITL (`remediation/review_queue.py`)
CLI: `python -m legal_rag.remediation.review list|show <id>|resolve <id> --field decision_date_bs --value ...`. A resolution (1) patches the JSON, (2) re-runs validation, (3) re-chunks and re-embeds only that document (upsert by deterministic chunk IDs), (4) appends `{original, corrected, field, rule_id}` to `data/corrections.jsonl` for later prompt/regex tuning.

---

## 5. Phase 3 — Paragraph-level chunking (`chunking/prakaran_chunker.py`)

- **One chunk per प्रकरण.** Merge a paragraph < `MIN_CHARS` (e.g. 120) with the next; split a paragraph > `MAX_CHARS` (e.g. 2500) on sentence boundaries (`।`) keeping `sub_idx`. Never split across paragraph numbers.
- Also emit: one **facts chunk** (split by sentence groups if long) and one **case header chunk** (metadata summary) so metadata queries match.
- Deterministic `chunk_id = uuid5(NAMESPACE, f"{doc_id}:{kind}:{para_no}:{sub_idx}")` → idempotent upserts.
- Embedded text = a short contextual prefix + paragraph: `"[{case_type} {case_no} | {decision_date} | {bench_type}] प्रकरण {n}: {text}"` (stored text for display stays raw).
- Chunk payload/metadata:

```json
{
  "chunk_id": "...", "doc_id": "...", "kind": "paragraph|facts|header",
  "paragraph_no": 12, "sub_idx": 0, "text": "...", "page_start": 4, "page_end": 4,
  "case_type": "...", "case_numbers": ["..."], "year_bs": "2080", "decision_date_bs": "2080-05-12",
  "bench_type": "संयुक्त इजलास", "judges": ["..."],
  "referenced_acts": ["..."], "referenced_sections": ["..."], "referenced_rules": ["..."],
  "cited_precedents": ["..."], "source_url": "...", "extraction_confidence": 0.91
}
```

---

## 6. Phase 4 — Embedding, indexing, search API

### 6.1 Embeddings (`indexing/embedder.py`)
- Default: **Gemini embeddings (`GEMINI_EMBED_MODEL`)** — multilingual (Nepali/Devanagari supported), free tier, no GPU in Docker. Use task types `RETRIEVAL_DOCUMENT` for chunks and `RETRIEVAL_QUERY` for queries; batch requests; cache by text hash in `data/embed_cache.sqlite`.
- Justify in README/ARCHITECTURE; mention `bge-m3` as the self-hosted alternative (dense + sparse in one model, strong multilingual) if quota/privacy matter.
- Make the embedder an interface so it can be swapped.

### 6.2 Vector DB: Qdrant
- Collection `verdict_chunks`, cosine, dim from model. Payload indexes on `year_bs` (keyword), `bench_type` (keyword), `case_type`, `doc_id`, `referenced_acts`, `kind`.

### 6.3 BM25 (`indexing/bm25.py`)
- `rank_bm25` over all chunk texts, rebuilt/persisted to `data/bm25.pkl` at ingest and loaded by the API. Tokenizer: NFC normalize, digits→ASCII, strip punctuation incl. `।`, split on whitespace, drop a small Nepali stopword list (`को, का, की, मा, ले, लाई, हो, छ, र, पनि, यो, त्यो ...`). Apply payload filters **before** scoring (filter the candidate id set).

### 6.4 Hybrid retrieval (`retrieval/hybrid.py`)
1. Rewrite/expand query (§6.5).
2. Dense top-N (N=50, with Qdrant filter) and BM25 top-N (same filters).
3. **RRF**: `score = Σ 1/(k + rank_i)`, `k=60`; weights configurable; `use_hybrid=false` → dense only.
4. Group/annotate by parent `doc_id` and attach parent case context (title/parties/date/bench/facts snippet) to each hit; optional dedupe cap of 2–3 chunks per doc for diversity.

### 6.5 Vague-query resolution (`retrieval/query_rewrite.py`)
- Pipeline: (a) deterministic **glossary lookup** (`glossary.json`: lay phrase → formal concepts, e.g. "जग्गा हडप" → `लिखत दर्ता, हक छाडिदिने, कित्ताकाटको ...`; "तलब नदिएको" → `श्रम ऐन, पारिश्रमिक`; "कसैले मलाई ठगी गर्‍यो" → `ठगी, मुलुकी अपराध संहिता`; start with ~30 entries relevant to law topics, easy to extend); (b) **LLM rewrite** with `prompts/query_rewrite_v1.md` → JSON `{formal_query, legal_concepts[], candidate_acts[], keywords[]}`; (c) merge original + expansions; run both original and expanded queries through retrieval and RRF-fuse. Cache rewrites. If Gemini fails, fall back to glossary only.
- Return the rewrite in the response (`query_interpretation`) for transparency.

### 6.6 API (`api/main.py`)
- `GET /health`
- `POST /api/v1/verdicts/search` (Pydantic v2)

Request:
```json
{
  "query": "अन्तरिम आदेश जारी हुने आधार र शर्तहरू के के हुन्?",
  "top_k": 5,
  "filters": {"year_bs": "2080", "bench_type": "संयुक्त इजलास"},
  "use_hybrid": true
}
```
Response:
```json
{
  "query": "...",
  "query_interpretation": {"formal_query": "...", "legal_concepts": ["..."], "used_glossary": true},
  "results": [{
    "rank": 1,
    "score": 0.0312, "dense_score": 0.81, "bm25_score": 7.4, "rrf_score": 0.0312,
    "citation": {"doc_id": "...", "paragraph_no": 12, "page": 4, "source_url": "..."},
    "chunk_text": "...",
    "relevant_facts": "...",
    "case": {"case_numbers": ["..."], "case_type": "...", "decision_date_bs": "...", "bench_type": "...", "parties": {"plaintiff": "...", "defendant": "..."}},
    "referenced_acts": ["..."]
  }],
  "total_candidates": 87
}
```
- Validate `top_k` 1–50; empty-result handling; useful 4xx/5xx; OpenAPI docs at `/docs`. Add `curl` examples to README. Include an `examples/search_requests.sh`.

---

## 7. Phase 5 — ARCHITECTURE.md (2–3 pages)

Write real prose, tied to what is implemented. Required sections:

1. **Error detection, monitoring & remediation** — per-doc confidence score persisted in a table (Postgres: `documents`, `pages`, `errors`, `reviews`); metrics (Prometheus): pages at each OCR level, error rate by rule, recitation rate, mean confidence, review queue depth/age; Grafana alerts on drift (e.g., recitation rate spike after prompt change). **Dashboard concepts:** doc list sorted by confidence; side-by-side PDF page vs extracted text with highlighted failing fields; diff between OCR levels / prompt versions; one-click correct & re-ingest; error heatmap by rule/year/bench. **HITL loop:** corrections → patch JSON → re-chunk → upsert vectors by deterministic IDs → `corrections.jsonl` feeds regex fixes, few-shot examples, and prompt-eval regression set; track accuracy before/after.
2. **Recitation & numeric precision** — per-page OCR, strip splitting, prompt variants, lower temp, Tesseract fallback, no whole-PDF calls; text-layer cross-check where usable; for numbers: normalize, regex format check, BS calendar validity, cross-field consistency (case-no year ≤ decision year; date vs file header/year folder), double-read (two independent OCR passes agree → accept, else review), never let LLM "fix" digits without grounding; quarantine before vector ingestion (only `passed*` docs indexed).
3. **Act ↔ Niyamawali linking** (see §9 for the implemented/prototyped part).
4. **Granular indexing & vague queries** — paragraph chunks with contextual prefix + parent payload; hit → parent expansion (fetch facts/header, neighbors ±1 paragraph); doc-level aggregation; lay-term glossary + LLM concept mapping + (future) concept→Act index and query-intent classifier.
5. **Production scaling** — scheduler (cron/Airflow/Prefect) → crawl discovery (hash/ETag dedupe) → queue (Redis/SQS + Celery/RQ) with idempotent tasks, exponential-backoff retries, DLQ; object storage for PDFs; stage-wise workers; rate-limit-aware Gemini pool; health checks, heartbeat, freshness SLO ("latest NKP issue ingested within 24h"), alerting; blue/green vector collection reindex; schema versioning.

---

## 8. Phase 6 — Tests & demo data

- Unit tests (pytest): Devanagari digit conversion, BS date validation (valid/invalid/edge month lengths), case-number patterns, paragraph numbering monotonic logic, chunker boundaries & ID determinism, RRF math, rule registry on injected faults, API smoke test with a mocked embedder.
- `make`/script: `scripts/run_demo.sh` runs pipeline + sample curl queries; save sample outputs to `examples/`.
- Commit: raw PDFs, processed JSONs, `ingestion_error_log.json`.

---

## 9. Act ↔ Niyamawali linking (design + light prototype)

`linking/act_niyamawali.py` — small prototype over a handful of titles (hand-seeded list or those cited in the 2 docs):
1. **Exact/normalized match:** strip `ऐन/नियमावली/नियमाली`, year (`२०७४`), whitespace, honorific variants → compare base names (`श्रम ऐन, २०७४` ↔ `श्रम नियमावली, २०७५`).
2. **Fuzzy:** token-set Jaro-Winkler / char n-gram TF-IDF on normalized base names.
3. **Semantic:** embed titles + preambles/enabling clause; cosine; LLM adjudication for borderline pairs.
4. **Structural signal:** niyamawali text typically says "ऐनको दफा X बमोजिम बनेको" → regex the enabling-section reference and resolve to the Act.
5. Output edges `{act_id, rules_id, method, score, evidence_span, status}` into `data/act_rule_links.json`; below threshold → HITL confirm; confirmed links stored as graph edges (Neo4j/Postgres) and used at query time to expand "Act X" queries to its rules, and vice versa.

Document the above in ARCHITECTURE.md; mark clearly what is implemented vs designed.

---

## 10. README.md must contain

Overview diagram (ASCII/mermaid), prerequisites, `.env` variables, one-command Docker run, how to run steps individually, where outputs land, curl examples, how to run tests, HITL CLI usage, known limitations.

---

## 11. AI-usage evidence (honest, real)

- **`AGENTS.md`** (committed, project-specific): stack, layout, rules from §0, commands to run tests, "deterministic vs LLM" policy, commit-message policy, "never fabricate logs" rule, Devanagari handling rules.
- **`prompts/`**: store the actual prompts used; `CHANGELOG.md` records each iteration (v1 → v2…) with the trigger (e.g., "v1 hit RECITATION on page 3 → v2 forbids verbatim long reproduction, asks per-line transcription").
- **`docs/ai-usage.md` (≤1 page):** models/versions used (the coding agent model and the Gemini runtime model), which files were AI-generated vs hand-written and why, approximate API/token spend (from `data/usage.json`), one thing you'd do differently.
- **`docs/ai-failures.md` (≥3 entries):** for each — file/line, what the model produced, how it was detected, the fix. **Entries must be real**: when the agent makes a mistake during the build (wrong BS date table, regex that swallowed section numbers as paragraphs, wrong Qdrant API usage, async/rate-limit bug, etc.), append it immediately with the commit hash of the fix. The human (me) must review these before submission.
- Git history intact; no squash.

---

## 12. Suggested commit sequence

1. `chore: scaffold repo, docker, config`
2. `feat: nkp scraper + raw PDFs`
3. `feat: page rasterization + gemini client w/ retry & usage tracking`
4. `feat: resilient OCR ladder`
5. `feat: normalization + BS date validation (+tests)`
6. `feat: metadata/sections/paragraph parsers`
7. `feat: validation rules + error log`
8. `feat: remediation ladder + HITL queue`
9. `feat: prakaran chunker`
10. `feat: embeddings + qdrant + bm25`
11. `feat: hybrid retrieval + RRF + query rewrite`
12. `feat: FastAPI search endpoint`
13. `docs: ARCHITECTURE, README, ai-usage, ai-failures`
14. `test: unit + smoke tests; final docker run verified`

---

## 13. Final acceptance checklist

- [ ] `docker compose up --build` works end to end from a clean clone
- [ ] ≥2 real NKP PDFs in `data/raw/`, structured JSONs in `data/processed/`
- [ ] `data/ingestion_error_log.json` has real (or clearly labelled injected) errors with severity, doc IDs, fields
- [ ] Paragraph chunks respect प्रकरण boundaries; metadata includes acts/rules/precedents
- [ ] `/api/v1/verdicts/search` returns paragraph numbers, scores, facts, chunk text; hybrid + filters work; vague query demo works
- [ ] `/docs` Swagger live; curl examples in README
- [ ] ARCHITECTURE.md covers all 5 questions with emphasis on monitoring/HITL
- [ ] `AGENTS.md`, `prompts/`, `docs/ai-usage.md`, `docs/ai-failures.md` (≥3 real entries) present
- [ ] Git history not squashed; `.env` not committed; private repo shared with `bishantad@gmail.com` and `kshitizrimal2016@gmail.com`
- [ ] Deadline: **28 Nov 2026, 11:59 PM**
