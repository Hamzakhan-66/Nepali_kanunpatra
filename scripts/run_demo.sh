#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-src}"

echo "=== Running Nepali Legal RAG pipeline ==="
python -m legal_rag.pipeline run --all --max-pages 8

echo "=== Running fault-injection demo ==="
python -m legal_rag.validation.demo_faults > /dev/null

echo "=== Running unit & smoke tests ==="
pytest -v

echo "=== Checking API search endpoints ==="
bash examples/search_requests.sh
