#!/usr/bin/env bash
# MERIT-CXR main pipeline runner (Experiment C: OFF Stage 1 + R1 Lateral Expert + Stage 2 Context).
#
# All machine-specific paths come from `configs/paths.yaml` (or `configs/env_config.yaml`)
# and environment variables below — never hardcode user home directories or mount paths here.
#
# Usage:
#   RUNTIME_DIR=/path/to/runtime bash scripts/run_main_pipeline.sh --dry-run
set -euo pipefail

PY="${PY:-python3}"
RUNTIME_DIR="${RUNTIME_DIR:?Set RUNTIME_DIR to an external writable workspace outside the Git repo}"
CONFIG="${CONFIG:-configs/experiments/c_r1_context.yaml}"
DRY_RUN_FLAG=""
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN_FLAG="--dry-run"
fi

echo "[merit-cxr] Preflight check..."
if [[ -z "$DRY_RUN_FLAG" ]]; then
  "$PY" scripts/vm_preflight.py --stage 1
fi

echo "[merit-cxr] Stage 1 (OFF) — Phases 1a, 1b, 1c"
for phase in phase1a phase1b phase1c; do
  "$PY" -m merit_cxr train stage1 \
    --config "$CONFIG" \
    --phase "$phase" \
    --runtime-dir "$RUNTIME_DIR" \
    $DRY_RUN_FLAG
done

echo "[merit-cxr] Stage 2 (MedGemma 1.5 4B QLoRA, paper_context + cutpoints + R1 override)"
"$PY" -m merit_cxr train stage2 \
  --config "$CONFIG" \
  --runtime-dir "$RUNTIME_DIR" \
  $DRY_RUN_FLAG

echo "[merit-cxr] Done. See $RUNTIME_DIR/runs/ for config.resolved.yaml and manifest.json."
