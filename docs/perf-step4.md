# Performance After Step 4 (Async Endpoint, GZip, Response TTL Cache)

- **Generated:** 2026-11-27T18:21:23.271752+00:00
- **Workload:** 10 golden queries (5 precise, 5 vague) × 5 repeats = 50 requests

## All Queries

| Stage | p50 (ms) | p95 (ms) | Mean (ms) |
|---|---|---|---|
| `rewrite` | 0.00 | 3.34 | 0.40 |
| `embed_query` | 0.00 | 2.87 | 0.40 |
| `dense` | 0.00 | 3.02 | 0.50 |
| `bm25` | 0.00 | 0.69 | 0.10 |
| `rrf` | 0.00 | 0.03 | 0.01 |
| `parent_context` | 0.00 | 0.02 | 0.00 |
| `total` | 0.09 | 6.72 | 1.20 |
| `http_ms` | 5.80 | 12.97 | 6.68 |

## Precise Queries (5)

| Stage | p50 (ms) | p95 (ms) | Mean (ms) |
|---|---|---|---|
| `rewrite` | 0.00 | 3.43 | 0.30 |
| `embed_query` | 0.00 | 1.26 | 0.31 |
| `dense` | 0.00 | 3.69 | 0.49 |
| `bm25` | 0.00 | 0.57 | 0.08 |
| `rrf` | 0.00 | 0.03 | 0.01 |
| `parent_context` | 0.00 | 0.02 | 0.00 |
| `total` | 0.09 | 6.94 | 1.02 |
| `http_ms` | 5.27 | 11.71 | 5.95 |

## Vague / Lay Queries (5)

| Stage | p50 (ms) | p95 (ms) | Mean (ms) |
|---|---|---|---|
| `rewrite` | 0.00 | 3.08 | 0.50 |
| `embed_query` | 0.00 | 2.87 | 0.48 |
| `dense` | 0.00 | 3.01 | 0.52 |
| `bm25` | 0.00 | 0.83 | 0.12 |
| `rrf` | 0.00 | 0.03 | 0.01 |
| `parent_context` | 0.00 | 0.02 | 0.00 |
| `total` | 0.10 | 6.71 | 1.37 |
| `http_ms` | 6.23 | 12.97 | 7.41 |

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
