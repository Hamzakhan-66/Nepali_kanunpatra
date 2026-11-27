#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-/app/src}"
export DATA_DIR="${DATA_DIR:-/app/data}"

# Single-container mode: if QDRANT_LOCAL_PATH is unset and QDRANT_URL is not reachable,
# automatically switch to embedded local Qdrant storage so one `docker run` works standalone.
if [ -z "${QDRANT_LOCAL_PATH:-}" ]; then
  QDRANT_CHECK_URL="${QDRANT_URL:-http://localhost:6333}"
  if ! curl -sf "${QDRANT_CHECK_URL}/collections" >/dev/null 2>&1; then
    echo "External Qdrant not reachable at ${QDRANT_CHECK_URL}; using embedded QDRANT_LOCAL_PATH=${DATA_DIR}/qdrant_local"
    export QDRANT_LOCAL_PATH="${DATA_DIR}/qdrant_local"
  fi
fi

# Ensure index exists on startup if running standalone without Compose's pipeline service
if [ ! -f "${DATA_DIR}/bm25.pkl" ] || { [ -n "${QDRANT_LOCAL_PATH:-}" ] && [ ! -d "${QDRANT_LOCAL_PATH}" ]; }; then
  echo "Building search indexes via pipeline..."
  python -m legal_rag.pipeline run --all --allow-mock-embedder
fi

echo "Starting Nepali Legal RAG API & Chatbot UI on 0.0.0.0:8000..."
exec uvicorn legal_rag.api.main:app --host 0.0.0.0 --port 8000
