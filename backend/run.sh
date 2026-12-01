#!/usr/bin/env bash
# Start the RKA backend from the repository root:  backend/run.sh [extra uvicorn args]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:$ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
exec python -m uvicorn backend.app.main:app --host "${RKA_HOST:-0.0.0.0}" --port "${RKA_PORT:-8000}" "$@"
