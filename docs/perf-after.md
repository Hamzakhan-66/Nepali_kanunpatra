# Performance After Optimization (Steps 1-6)

- **Generated:** 2026-11-27T18:29:20.257463+00:00
- **Workload:** 10 golden queries (5 precise, 5 vague) × 5 repeats = 50 requests

## Before vs After Summary (All Queries — 10 Golden Queries × 5 Rounds = 50 Requests)

| Metric | Before (`perf-before.md`) p50 | After (`perf-after.md`) p50 | Before p95 | After p95 | Before Mean | After Mean |
|---|---|---|---|---|---|---|
| `rewrite` | 14979.26 ms | 0.00 ms | 15167.99 ms | 3.42 ms | 14775.66 ms | 0.42 ms |
| `embed_query` | 1.48 ms | 0.00 ms | 15303.52 ms | 2.58 ms | 2035.42 ms | 0.39 ms |
| `dense` | 1.97 ms | 0.00 ms | 4.98 ms | 2.93 ms | 2.86 ms | 0.50 ms |
| `bm25` | 0.44 ms | 0.00 ms | 1.09 ms | 0.71 ms | 0.62 ms | 0.10 ms |
| `rrf` | 0.03 ms | 0.00 ms | 0.05 ms | 0.03 ms | 0.04 ms | 0.01 ms |
| `parent_context` | 0.03 ms | 0.00 ms | 0.15 ms | 0.02 ms | 0.09 ms | 0.00 ms |
| `total` | 15025.97 ms | 0.09 ms | 29925.74 ms | 6.96 ms | 16814.77 ms | 1.13 ms |
| `http_ms` | 15027.70 ms | 6.04 ms | 29927.64 ms | 13.14 ms | 16816.83 ms | 6.74 ms |

## All Queries

| Stage | p50 (ms) | p95 (ms) | Mean (ms) |
|---|---|---|---|
| `rewrite` | 0.00 | 3.42 | 0.42 |
| `embed_query` | 0.00 | 2.58 | 0.39 |
| `dense` | 0.00 | 2.93 | 0.50 |
| `bm25` | 0.00 | 0.71 | 0.10 |
| `rrf` | 0.00 | 0.03 | 0.01 |
| `parent_context` | 0.00 | 0.02 | 0.00 |
| `total` | 0.09 | 6.96 | 1.13 |
| `http_ms` | 6.04 | 13.14 | 6.74 |

## Precise Queries (5)

| Stage | p50 (ms) | p95 (ms) | Mean (ms) |
|---|---|---|---|
| `rewrite` | 0.00 | 3.14 | 0.30 |
| `embed_query` | 0.00 | 1.20 | 0.29 |
| `dense` | 0.00 | 3.51 | 0.48 |
| `bm25` | 0.00 | 0.51 | 0.08 |
| `rrf` | 0.00 | 0.03 | 0.01 |
| `parent_context` | 0.00 | 0.02 | 0.00 |
| `total` | 0.09 | 6.55 | 1.00 |
| `http_ms` | 5.16 | 11.28 | 5.91 |

## Vague / Lay Queries (5)

| Stage | p50 (ms) | p95 (ms) | Mean (ms) |
|---|---|---|---|
| `rewrite` | 0.00 | 3.42 | 0.54 |
| `embed_query` | 0.00 | 2.89 | 0.49 |
| `dense` | 0.00 | 2.92 | 0.51 |
| `bm25` | 0.00 | 0.82 | 0.12 |
| `rrf` | 0.00 | 0.03 | 0.01 |
| `parent_context` | 0.00 | 0.02 | 0.00 |
| `total` | 0.10 | 6.96 | 1.26 |
| `http_ms` | 6.43 | 13.14 | 7.57 |

## Top-3 Citation Snapshot

- `अंश चलन् र विवाह प्रमाण सम्बन्धी मुद्दामा प्रमाण ऐनको व्यवस्था के छ?` → `['nkp-b3d34f8cc343:p4', 'nkp-b3d34f8cc343:p5', 'nkp-b3d34f8cc343:p2']`
- `मुलुकी देवानी संहिता २०७४ दफा ६७ अनुसार विवाह प्रमाणित हुने आधार` → `['nkp-b3d34f8cc343:p8', 'nkp-b3d34f8cc343:p0', 'nkp-b3d34f8cc343:p2']`
- `निजामती सेवा ऐन २०४९ दफा २१ र २२ बमोजिम बढुवा प्रक्रिया` → `['nkp-85e4ebefc113:p2', 'nkp-85e4ebefc113:p0', 'nkp-85e4ebefc113:p0']`
- `उत्प्रेषण र परमादेश रिट निवेदनमा अन्तरिम आदेश जारी हुने आधार` → `['nkp-85e4ebefc113:p0', 'nkp-85e4ebefc113:p0', 'nkp-85e4ebefc113:p0']`
- `प्रमाण ऐन २०३१ दफा १० अनुसार सहमति कागजको कानूनी मान्यता` → `['nkp-b3d34f8cc343:p9', 'nkp-b3d34f8cc343:p5', 'nkp-b3d34f8cc343:p0']`
- `अंश र दोस्रो विवाह बारे अदालतको निर्णय` → `['nkp-b3d34f8cc343:p0', 'nkp-b3d34f8cc343:p0', 'nkp-b3d34f8cc343:p0']`
- `कर्मचारी बढुवा रोकेको विरुद्ध के उपचार छ?` → `['nkp-85e4ebefc113:p0', 'nkp-85e4ebefc113:p0', 'nkp-85e4ebefc113:p0']`
- `बिरामी मान्छेलाई सहीछाप गराएको कागज मान्य हुन्छ कि हुँदैन?` → `['nkp-b3d34f8cc343:p5', 'nkp-b3d34f8cc343:p9', 'nkp-b3d34f8cc343:p4']`
- `जागिरमा पदपूर्ति सूचनामा नाम छुटाए के गर्ने?` → `['nkp-85e4ebefc113:p0', 'nkp-85e4ebefc113:p0', 'nkp-85e4ebefc113:p0']`
- `अन्तरिम आदेश रोक्का गर्न के चाहिन्छ?` → `['nkp-85e4ebefc113:p0', 'nkp-85e4ebefc113:p0', 'nkp-85e4ebefc113:p0']`
