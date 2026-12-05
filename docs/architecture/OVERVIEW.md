# MERIT-CXR Architecture Overview

MERIT-CXR is organized as a modular, layered Python package (`src/merit_cxr/`) separating neural architectures, training orchestration, calibration/cue logic, prompts, inference, evaluation, and runtime infrastructure.

## System Architecture

```mermaid
flowchart TB
    CLI["cli/ (python -m merit_cxr)"] --> RT["runtime/ (config, artifacts, checkpoints, cache)"]
    CLI --> DATA["data/ (labels, manifest, context, transforms, preprocessing)"]
    CLI --> TRAIN["training/ (stage1, r1, stage2, losses, grad_cache)"]
    CLI --> INF["inference/ (extract_features, classify, generate)"]
    CLI --> CUE["cues/ (calibrate, rules, build)"]
    CLI --> EVAL["evaluation/ (classification, nlg, chexbert, bootstrap, tables)"]

    TRAIN --> MODELS["models/ (encoders, meta_former, mhcac, fusion, reporting)"]
    INF --> MODELS
    TRAIN --> CUE
    INF --> CUE
    TRAIN --> PROMPTS["prompts/ (builder, templates, policies)"]
    INF --> PROMPTS
    MODELS -. "lazy only (Stage 1)" .-> LAVIS["third_party/lavis/"]
    EVAL --> SCHEMAS["schemas.py"]
    CUE --> SCHEMAS
```

## Stage Breakdown & Research Invariants

### Stage 1 — Representation Learning & Three-Class Classification
- **Encoders (`merit_cxr.models.encoders`)**: Frozen/selectively unfrozen `BioViL-T` (448px, 196 tokens), `PubMedCLIP` (224px native preprocess, 50 tokens), and `MedCLIP-Swin` (224px, 50 tokens) projected via `SharedVisualTokenProjector` into 296 shared 1408-d visual tokens (`10%` training-time random feature masking).
- **META-Former (`merit_cxr.models.meta_former`)**: BLIP-2 Q-Former with 32 learned visual query tokens, cross-attention every 2 layers, trained with SigLIP-style ITC + GradCache (batch 128 in 32-study chunks) + ITM + LM.
- **MHCAC (`merit_cxr.models.mhcac`)**: 6-layer Multi-Head Cross-Attention Classifier with 8 common expert tokens and 14 pathology-specific expert tokens predicting 14 CheXpert findings × 3 classes (`Negative=0, Positive=1, Uncertain=2`). Teacher text branch is strictly training-only; inference uses visual tokens alone.
- **Three-phase schedule (`merit_cxr.training.stage1.phases`)**: Phase 1a (META-Former alignment + ITC gate) -> Phase 1b (MHCAC classification + progressive META-Former fade-out) -> Phase 1c (joint fine-tuning with shallow encoder unfreeze).
- **Feature-level View Fusion (`merit_cxr.models.fusion.view_fusion`)**: Optional anchor-query / aux-key-value cross-attention module with zero-init output projection. Retained as a research ablation (`configs/experiments/view_fusion.yaml`), disabled (`OFF`) in the main pipeline.

### R1 Lateral Expert — Output-Level Residual Stacking
- **Architecture (`merit_cxr.models.lateral`, `merit_cxr.models.fusion.r1`)**: Separate `MedCLIP-Swin + LoRA` (rank 8, alpha 16, stages 2–3) trained on lateral radiographs of paired frontal+lateral (`PL`) studies.
- **Fusion rule**: Combined at the output log-probability level via L-BFGS-B fitted per finding on train/val `PL` studies:
  $$z_f = \log p_f^{\text{OFF}} + a_f \log p_f^{\text{lateral}} + b_f, \quad 0 \le a_f \le 3$$
- **Missing-lateral invariant**: Non-`PL` studies (frontal-only or other view combinations) retain `OFF` predictions bit-for-bit untouched.

### Stage 2 — Abnormality- & Context-Guided Report Generation
- **Model (`merit_cxr.models.reporting`)**: `google/medgemma-1.5-4b-it` loaded in 4-bit NF4 (`bfloat16` compute) with LoRA (`r=8, alpha=16`) strictly on language-tower linear projections and a trainable linear projector mapping 32 Q-Former tokens into MedGemma's embedding space (`SoftTokenEmbeddingWrapper`).
- **Inputs**: 32 projected visual tokens, calibrated P/N/U abnormality cues (validation severity cutpoints in B/C; Eq. 22 ROC thresholds in A), clinical indication, and strictly earlier prior study `FINDINGS` (zero future leakage).
- **Training cues**: `oracle_mix` (80% ground-truth labels / 20% predicted Stage-1/R1 cues during training only; inference never reads ground-truth labels).

## Architectural Boundaries
1. **Stage-1 / Stage-2 Isolation**: Native Stage-2 (`medgemma_direct`) never imports LAVIS or Stage-1 vision encoders (`tests/test_native_independence.py`).
2. **Acyclic Cues & Metrics**: `schemas` -> `cues.rules` -> `evaluation.classification` -> `cues.calibrate`.
3. **Three Classes Everywhere (D-023)**: Enforced statically and dynamically by `tests/test_three_class_only.py`.
