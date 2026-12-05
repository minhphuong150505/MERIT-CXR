# Quick Start

## 1. Verify Package & Unified CLI (No GPU / No Dataset Required)

```bash
python -m pip install --no-deps --no-build-isolation -e .
python -m merit_cxr --version
python -m merit_cxr --help
```

## 2. Inspect Resolved Experiment Presets via `--dry-run`

```bash
# Experiment A: META-CXR paper input config on OFF
python -m merit_cxr train stage2 --config configs/experiments/a_paper_inputs.yaml --dry-run

# Experiment B: OFF + Stage-2 Context (OFFCTX)
python -m merit_cxr train stage2 --config configs/experiments/b_off_context.yaml --dry-run

# Experiment C: MERIT-CXR Main Pipeline (OFF + R1 + Stage-2 Context)
python -m merit_cxr train stage2 --config configs/experiments/c_r1_context.yaml --dry-run

# Override any config parameter from CLI
python -m merit_cxr train stage2 \
  --config configs/experiments/c_r1_context.yaml \
  --override stage2.seed=17 \
  --override stage2.train_epochs=1 \
  --dry-run
```

## 3. Run CPU Quality Gates

```bash
make check
# Equivalent to:
#   ruff check .
#   python scripts/check_notebook_privacy.py --all-tracked
#   CUDA_VISIBLE_DEVICES="" pytest tests/ -q
```
