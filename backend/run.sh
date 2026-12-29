#!/usr/bin/env bash
# Start the RKA backend from the repository root:  backend/run.sh [extra uvicorn args]
# Listens on 127.0.0.1; RKA_HOST=0.0.0.0 needs an access key (RKA_TUNNEL_TOKEN), see backend/__main__.py.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:$ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
exec python -m backend "$@"
