# Debugging Guide

## Common Failure Modes & Where to Look

| Symptom | Root Cause | Where to Debug |
|---|---|---|
| `FileNotFoundError: Paths config not found` | Private `configs/paths.yaml` (or `configs/env_config.yaml`) not created yet | `src/merit_cxr/runtime/config.py`, copy `configs/paths.example.yaml` |
| `RetiredConfigKey` error at Stage-1 startup | YAML names a retired binary-framing (D-023) or deleted-experiment (D-029) key | `src/merit_cxr/training/stage1/retired_keys.py` |
| Stage-1 record cache misses unexpectedly | `mimic_cxr_full.yaml` or split CSV mtime/size changed, or `--seed` / `--stage1-options` differed | `src/merit_cxr/runtime/cache.py`, `src/merit_cxr/training/stage2/engine.py::stage1_cohort_fingerprint` |
| `CacheIncompatibleError` on feature cache | Encoder list, `anchor_only`, or split identity changed | `src/merit_cxr/runtime/cache.py::CacheSignature` |
| `cue override: PL records agree with OFF's cues on < 0.99` | R1 override `.npz` does not match Stage-1 checkpoint, finding order, or `--cue-rule` (`cutpoints` vs `paper_thresholds`) | `src/merit_cxr/cues/build.py::apply_r1_cues` |
| `FileNotFoundError: no trainer state to resume from` | Attempting to resume from weights alone without `trainer_state.pt` | `src/merit_cxr/runtime/checkpoints.py::CheckpointManager` |
| CUDA OOM in Stage 2 MedGemma 4B | Missing `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` or concurrent GPU process | Check `nvidia-smi`, `pgrep`, export `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| `ImportError` in `third_party/lavis/models/blip2_models/Qformer.py` | `transformers>=5.0` removed legacy `apply_chunking_to_forward` | Pin `transformers==4.53.2` per `environments/stage1.lock.txt` |
| `medgemma_direct` fails Stage-1 isolation test | New top-level import of LAVIS, encoders, or MHCAC added to a Stage-2 module | `tests/test_native_independence.py`, move import lazily into `src/merit_cxr/models/stage1.py` |
