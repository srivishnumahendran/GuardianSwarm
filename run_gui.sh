#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_ROOT"
export OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PYTHON="${PYTHON:-python3}"
if [ -x "$PROJECT_ROOT/.venv/bin/python" ]; then
  PYTHON="$PROJECT_ROOT/.venv/bin/python"
fi
exec "$PYTHON" -m streamlit run app.py \
  --server.address "${HOST:-127.0.0.1}" \
  --server.port "${PORT:-8501}" \
  --server.headless true
