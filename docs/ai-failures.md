# AI Failures & Real Build Incidents Log

Every entry below records a genuine defect or mismatch observed while building and running this repository, how it was detected, and the commit that fixed it.

---

### 1. NKP Scraper 404 on `nkp.gov.np//publication/materials/*.pdf` & WAF Rejection
- **File / Location:** `src/legal_rag/scraper/nkp_scraper.py` (`scrape_nkp_pdfs`, `_candidate_download_urls`)
- **What the model produced:** The initial scraper requested `https://nkp.gov.np/nkppdf` with a minimal `Mozilla/5.0` header and downloaded the extracted `https://nkp.gov.np//publication/materials/<id>.pdf` links directly, while filtering for `max_pages=25`.
- **How it was detected:** Live inspection got an F5 WAF `"Request Rejected"` HTML page with minimal headers, and after adding full Chrome headers, all 221 PDF links on `/nkppdf` returned `404 Not Found`. Probing `https://nkp.gov.np/bulletin` revealed the live PDFs are served from `https://supremecourt.gov.np/publication/materials/<id>.pdf`, and NKP PDFs are 172–212 page full volumes rather than single verdicts.
- **Fix (Commit `c9e1e77`):** Added full browser headers, `_candidate_download_urls()` fallback to `supremecourt.gov.np`, `/bulletin` fallback index, and increased `max_pages=250` to ingest real NKP volumes (`102994.pdf`, `104566.pdf`).

---

### 2. Legacy Kantipur/Preeti Mojibake Bypassing `is_text_layer_usable`
- **File / Location:** `src/legal_rag/extraction/normalize.py` (`ALPHA_NUM_CHAR_RE`), `src/legal_rag/extraction/pdf_pages.py` (`is_text_layer_usable`)
- **What the model produced:** `ALPHA_NUM_CHAR_RE` only matched `[\u0900-\u097FA-Za-z0-9]`, ignoring Latin-1 Supplement / Latin-Extended codepoints (`\u00A1-\u024F`). As a result, garbled Kantipur font text (`पाि±क ÿकाशन`, `सवō¸च अदालत`, `Æयायाधीश ®ी`) scored `devanagari_ratio=0.94–1.00` and passed `max_garbage=0.25`.
- **How it was detected:** Running PyMuPDF text extraction on the real downloaded NKP PDFs (`data/raw/102994.pdf` and `data/raw/104566.pdf`) and printing `devanagari_ratio` and `garbage_ratio` per page.
- **Fix (Commits `3835a85` and `e1d6ae0`):** Included `\u00C0-\u024F` in `ALPHA_NUM_CHAR_RE`, added `legacy_font_mojibake_ratio()` (`[\u00A1-\u024F\uF000-\uF8FF]`), tightened `is_text_layer_usable()` thresholds (`max_mojibake <= 0.02`, `max_garbage <= 0.05`), and added `find_first_verdict_page()` to skip 12–14 pages of cover/TOC front matter.

---

### 3. `normalize_text` Pipe-to-Danda Regex Eating Line Breaks
- **File / Location:** `src/legal_rag/extraction/normalize.py` (`normalize_text`, line 82)
- **What the model produced:** `re.sub(r"(?<=[\u0900-\u097F])\s*\|\s*", " । ", out)` used `\s*`, which matched `\n` following a pipe character and collapsed multi-line paragraph breaks into a single line.
- **How it was detected:** `pytest` failure in `tests/test_normalize.py::test_normalize_text_preserves_newlines_and_strips_zero_width` (`AssertionError: assert '\n' in 'फैसला मिति: २०८०।०५।१२। १. पहिलो प्रकरण'`).
- **Fix (Commit `e1d6ae0`):** Changed `\s*` to horizontal whitespace `[ \t]*`.

---

### 4. Windows `pyarrow` Access Violation Triggered by `scikit-learn` Import
- **File / Location:** `src/legal_rag/linking/act_niyamawali.py` (`link_acts_and_rules`)
- **What the model produced:** Imported `TfidfVectorizer` and `cosine_similarity` from `scikit-learn`, which transitively imported `pandas` → `pyarrow` and crashed `pytest` during test collection with `Windows fatal exception: access violation` (`pyarrow/__init__.py` line 71) on Python 3.13.2. On the first pure-Python rewrite, the model also left a numpy-style 2D tuple index `sim_matrix[a_idx, r_idx]` on a nested `list[list[float]]`, raising `TypeError`.
- **How it was detected:** Running `pytest -v` in `.venv` (access violation first, then `TypeError` in `test_act_niyamawali_linking`).
- **Fix (Commit `5632ec9`):** Replaced `scikit-learn` with a zero-dependency pure-Python 2–4 char n-gram TF-IDF cosine similarity implementation and fixed `sim_matrix[a_idx][r_idx]`.

---

### 5. `BM25Okapi` Returning Zero Hits on Tiny Filtered Subsets
- **File / Location:** `src/legal_rag/indexing/bm25.py` (`BM25Index.search`)
- **What the model produced:** Filtered results with `if float(score) > 0.0`. On small 2-document corpora where every document contains the query tokens (`df == N`), `rank_bm25.BM25Okapi` produces negative IDF values and negative scores, dropping every matching chunk.
- **How it was detected:** `pytest` failure in `tests/test_rrf.py::test_bm25_filters_before_scoring` (`assert 0 == 1`).
- **Fix (Commit `23257fa`):** Kept chunks with non-zero query-token overlap and applied a positive overlap fallback score (`overlap * 0.01`) whenever raw `BM25Okapi` score `<= 0.0`.
