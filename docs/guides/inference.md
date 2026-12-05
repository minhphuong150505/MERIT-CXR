# Inference Guide

Ground-truth labels are **never** read during inference.

## Stage 1 — Classification Predictions & Visual Features

Run evaluate-only inference from any Stage-1 checkpoint to emit `<split>_predictions_epoch_best.npz` (containing 3-class probabilities, logits, and salted non-reversible study keys):

```bash
python -m merit_cxr predict \
  --config configs/inference/stage1.yaml \
  --checkpoint /path/to/stage1/checkpoint_best.pth \
  --output-dir /path/to/runtime/predictions/stage1
```

To precompute frozen-encoder feature caches for Phase 1a:

```bash
python -m merit_cxr predict \
  --config configs/inference/stage1.yaml \
  --mode extract-features \
  --output-dir /path/to/runtime/cache/anchor_features -- \
  --splits train val --anchor-only
```

## Stage 2 — Generating `FINDINGS` Reports

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m merit_cxr generate \
  --config configs/experiments/c_r1_context.yaml -- \
  --adapter /path/to/stage2_adapter \
  --stage1-checkpoint /path/to/stage1/checkpoint_best.pth \
  --cue-override /path/to/r1_cues_test.npz \
  --output-dir /path/to/runtime/predictions/stage2_test
```

Decoding defaults for reported numbers: `num_beams=4`, `length_penalty=2.0`, `max_new_tokens=256`, `do_sample=False`.
Output JSONL files carry study-level text and must remain on private storage outside Git.
