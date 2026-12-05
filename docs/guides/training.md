# Training Guide

All long runs should write into an **external writable runtime workspace** outside the Git repository (`--runtime-dir /path/to/runtime`). Never run two GPU jobs simultaneously on a single 16 GB card.

## Step 1 — Preprocess MIMIC-CXR-JPG

```bash
python -m merit_cxr preprocess -- \
  --raw-dir /path/to/mimic-cxr-jpg \
  --reports-root /path/to/mimic-cxr-reports/files \
  --output-dir /path/to/mimic-cxr-jpg/processed/full_allviews_v2

python -m merit_cxr preprocess --validate-only -- --section-mode findings_only
```

## Step 2 — Stage 1: Three-Phase Representation & MHCAC (`OFF`)

Phases:
- **1a**: META-Former alignment (`ITC` SigLIP + `GradCache` 128/32 + `ITM` + `LM`), MHCAC frozen. Stops early if the ITC alignment gate fails after 2 epochs.
- **1b**: MHCAC three-class classification (5 epochs for OFF), META-Former faded out over the first 10% of updates.
- **1c**: Joint classification + alignment with shallow encoder unfreeze (BioViL layer4 + projector, PubMedCLIP blocks 10–11).

```bash
for ph in phase1a phase1b phase1c; do
  python -m merit_cxr train stage1 \
    --config configs/experiments/c_r1_context.yaml \
    --phase "$ph" \
    --runtime-dir /path/to/runtime
done
```

Legacy shell launcher (auto-builds anchor feature cache and supports `RESUME=1`):
```bash
ROOT=/path/to/runtime/run_off PHASES="phase1a phase1b phase1c" \
  bash scripts/run_stage1_phases.sh
```

## Step 3 — Fit Validation Calibration (Never on Test)

```bash
# Validation cutpoints for Stage-2 cues (Experiments B and C)
python -m merit_cxr calibrate -- \
  --rule cutpoints \
  --predictions /path/to/val_predictions_epoch_best.npz \
  --output /path/to/runtime/calibration/cutpoints.json

# Per-class Eq. 22 ROC thresholds (Experiment A)
python -m merit_cxr calibrate -- \
  --rule paper_thresholds \
  --predictions /path/to/val_predictions_epoch_best.npz \
  --output /path/to/runtime/calibration/eq22.json
```

## Step 4 — R1 Lateral Expert (`MedCLIP-Swin + LoRA`) & Residual Stacking

1. Cache lateral/frontal `224x224` uint8 inputs for paired frontal+lateral (`PL`) studies (`scripts/lateral_lora_cache.py`).
2. Train 2-fold out-of-fold `MedCLIP-Swin + LoRA` lateral experts across seeds (`42, 17, 73`):
   ```bash
   python -m merit_cxr train lateral --config configs/training/lateral.yaml --step expert -- fit --help
   ```
3. Fit R1 prediction-level residual stacking (`z_f = log p_OFF + a_f log p_lateral + b_f`, `0 <= a_f <= 3`) and build Stage-2 cue override recipes (`scripts/r1_stage2_cues.py` for cutpoints, `scripts/r1_eq22_cues.py` for Eq. 22).

## Step 5 — Stage 2: MedGemma 1.5 4B QLoRA

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m merit_cxr train stage2 \
  --config configs/experiments/c_r1_context.yaml \
  --runtime-dir /path/to/runtime -- \
  --stage1-checkpoint /path/to/stage1/checkpoint_best.pth \
  --cue-override-train /path/to/r1_cues_train.npz \
  --cue-override-val /path/to/r1_cues_val.npz
```

Swap `--config` to `configs/experiments/a_paper_inputs.yaml` (Experiment A) or `configs/experiments/b_off_context.yaml` (Experiment B) without changing code.
