# Reproducibility Guide

## Standardized External Runtime Workspace

Keep all datasets, caches, checkpoints, predictions, and logs **outside** the Git checkout:

```text
<runtime_root>/
├── data/
├── cache/
└── runs/
    └── <experiment>__<seed>__<run_id>/
        ├── config.resolved.yaml    # Exact merged YAML + CLI overrides
        ├── manifest.json           # Git SHA, seed, splits, checkpoints, prompt, env versions
        ├── checkpoints/
        ├── adapters/
        ├── calibration/
        ├── predictions/
        ├── metrics/
        └── logs/
```

Pass `--runtime-dir /path/to/runtime` to `python -m merit_cxr train ...` to create this workspace automatically (it refuses to silently overwrite an existing `<experiment>__<seed>__<run_id>` directory).

## Deterministic Controls & Resume Guarantees

- **Seeds**: Stage 1 defaults to `seed=42`; Stage 2 defaults to `seed=16` (governing Python, NumPy, PyTorch, `oracle_mix`, and train-split augmentation draws).
- **Atomic resumable checkpoints**: `merit_cxr.runtime.checkpoints.CheckpointManager` writes `trainer_state.pt` atomically (temp file + POSIX rename) capturing optimizer, scheduler, AMP scaler, and full Python/NumPy/CPU/CUDA/DataLoader RNG streams.
- **Cache compatibility**:
  - Stage-1 record caches key on `stage1_cohort_fingerprint` (checkpoint file identity, config file identity, split CSV identity, threshold/cutpoint hash, cue rule, seed, and Stage-1 options).
  - Feature caches carry `CacheSignature` (`cache_signature.json`) and raise `CacheIncompatibleError` on encoder/split/config drift.
- **Anti-leakage protocol**: Validation cutpoints (`configs/stage1_cutpoints/*.json`), Eq. 22 thresholds (`configs/stage1_thresholds_eq22/*.json`), R1 residual parameters, and checkpoint selection are fitted strictly on train/validation; test splits are scored once.
