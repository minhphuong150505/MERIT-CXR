#!/usr/bin/env bash
# Preflight environment & GPU/disk/path verification before launching long runs.
# Usage: bash scripts/preflight.sh [1|2]
set -euo pipefail

STAGE="${1:-1}"
PY="${PY:-python3}"

exec "$PY" scripts/vm_preflight.py --stage "$STAGE"
