#!/usr/bin/env bash
set -euo pipefail

API_URL="${API_URL:-http://localhost:8000}"

echo "--- Health Check ---"
curl -sS "${API_URL}/health" | python -m json.tool

echo ""
echo "--- Hybrid Search with Metadata Filters ---"
curl -sS -X POST "${API_URL}/api/v1/verdicts/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "अन्तरिम आदेश जारी हुने आधार र शर्तहरू के के हुन्?",
    "top_k": 5,
    "filters": {"year_bs": "2080", "bench_type": "संयुक्त इजलास"},
    "use_hybrid": true
  }' | python -m json.tool

echo ""
echo "--- Vague / Colloquial Query Resolution Demo ---"
curl -sS -X POST "${API_URL}/api/v1/verdicts/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "कसैले मलाई ठगी गर्‍यो र जग्गा हडप्यो भने के कानूनी उपचार पाइन्छ?",
    "top_k": 5,
    "use_hybrid": true
  }' | python -m json.tool
