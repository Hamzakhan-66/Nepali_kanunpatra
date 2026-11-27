# Performance After Step 3 (Embedding Cache, Qdrant Tuning, BM25 Mask, Single-Trip Context)

- **Generated:** 2026-11-27T18:19:45.859192+00:00
- **Workload:** 10 golden queries (5 precise, 5 vague) × 5 repeats = 50 requests

## All Queries

| Stage | p50 (ms) | p95 (ms) | Mean (ms) |
|---|---|---|---|
| `rewrite` | 0.01 | 3.28 | 0.41 |
| `embed_query` | 0.04 | 2.63 | 0.43 |
| `dense` | 3.02 | 4.15 | 2.70 |
| `bm25` | 0.44 | 0.88 | 0.46 |
| `rrf` | 0.03 | 0.03 | 0.03 |
| `parent_context` | 0.02 | 0.02 | 0.02 |
| `total` | 3.40 | 6.42 | 3.38 |
| `http_ms` | 4.80 | 8.21 | 4.85 |

## Precise Queries (5)

| Stage | p50 (ms) | p95 (ms) | Mean (ms) |
|---|---|---|---|
| `rewrite` | 0.01 | 3.50 | 0.31 |
| `embed_query` | 0.04 | 2.55 | 0.35 |
| `dense` | 1.60 | 4.15 | 2.43 |
| `bm25` | 0.21 | 0.64 | 0.35 |
| `rrf` | 0.02 | 0.03 | 0.02 |
| `parent_context` | 0.02 | 0.02 | 0.02 |
| `total` | 2.50 | 7.24 | 3.02 |
| `http_ms` | 3.92 | 8.78 | 4.50 |

## Vague / Lay Queries (5)

| Stage | p50 (ms) | p95 (ms) | Mean (ms) |
|---|---|---|---|
| `rewrite` | 0.01 | 3.27 | 0.52 |
| `embed_query` | 0.05 | 2.74 | 0.50 |
| `dense` | 3.11 | 3.78 | 2.96 |
| `bm25` | 0.45 | 0.88 | 0.57 |
| `rrf` | 0.03 | 0.04 | 0.03 |
| `parent_context` | 0.02 | 0.02 | 0.02 |
| `total` | 3.65 | 6.18 | 3.74 |
| `http_ms` | 5.03 | 7.85 | 5.20 |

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
