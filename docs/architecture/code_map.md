# Code Map

Quick directory and module index for navigating `src/merit_cxr/`, `configs/`, `third_party/`, and `scripts/`.

## `src/merit_cxr/`

| Module | Purpose |
|---|---|
| `schemas.py` | `CHEXPERT_FINDINGS`, `CLASS_NAMES`, `PAPER_FIVE_FINDINGS`, `Stage1Context`, `ClassificationPredictions`, `GenerationRecord` |
| `cli/main.py` | Top-level `python -m merit_cxr` dispatcher (`preprocess`, `train`, `predict`, `calibrate`, `generate`, `evaluate`) |
| `data/labels.py` | 3-class CheXpert encoding and `blank_label_policy` (`negative` vs `ignore`) |
| `data/manifest.py`, `data/validate_manifest.py` | Stage-2 CSV manifest loading, target section cleaning, split-leakage validation |
| `data/context.py` | Clinical indication & strictly earlier prior `FINDINGS` extraction |
| `data/transforms.py` | Native PubMedCLIP 224 bicubic preprocessing |
| `data/preprocessing/{report_parser,mimic_cxr,explanation_masks}.py` | MIMIC report section extraction, split CSV construction, CheXmask/MS-CXR mask caching |
| `models/encoders/` | BioViL-T, PubMedCLIP, MedCLIP-Swin, RadDINO, `SharedVisualTokenProjector`, `StreamAdapter`, `feature_mask`, Swin `lora` |
| `models/meta_former.py` | Lazy facade to BLIP-2 Q-Former (32 visual tokens) |
| `models/mhcac/{classifier,explanation}.py` | 6-layer 3-class MHCAC and Grad-CAM hooks |
| `models/fusion/view_fusion.py` | Feature-level multi-view cross-attention (`ViewFusionModule`) |
| `models/fusion/r1.py` | Prediction-level log-probability residual stacking (`fit_r1_finding`, `apply_r1_split`, `r1_trainfit`, `r1_crossfit`) |
| `models/stage1.py` | Isolated lazy Stage-1 LAVIS checkpoint builder |
| `models/lateral.py` | MedCLIP-Swin + LoRA lateral expert model builder |
| `models/reporting/{medgemma,projector,capabilities}.py` | `VariantLLM` (MedGemma 1.5 4B QLoRA), `SoftTokenEmbeddingWrapper`, multimodal capability verification |
| `training/losses/stage1_losses.py` | 3-class `ClassificationLoss`, `AbnormalitySpecificLoss`, orthogonality, sparsity, MPC, view consistency |
| `training/grad_cache.py` | SigLIP ITC + GradCache config & lazy helper access |
| `training/stage1/{trainer,phases,retired_keys,itc_gate}.py` | Stage-1 3-phase training loop, transition fade-in/out, D-023/D-029 key guards, Phase 1a ITC gate |
| `training/r1/{train_expert,fit_fusion}.py` | Lateral Swin LoRA expert trainer & R1 stacking evaluator |
| `training/stage2/{trainer,engine,pipeline_modes,cue_sampling,utils}.py` | Stage-2 MedGemma QLoRA training orchestration, pipeline modes, 80/20 `oracle_mix` |
| `cues/{rules,calibrate,build,calibrate_runner}.py` | Leaf 3-class decision rules, validation cutpoint & Eq. 22 ROC calibration, R1 cue override recipes |
| `prompts/{builder,templates,paper_templates,policies,schemas,ontology,records,validation}.py` | Stdlib-only PromptBuilder (v2) + verbatim `paper` and `paper_context` templates |
| `inference/{extract_features,precompute_features,classify,generate}.py` | Feature cache precomputation, Stage-1 record building, classification/R1 inference, Stage-2 generation |
| `evaluation/{classification,paper_protocol,nlg,chexbert,bootstrap,baselines,view_keys,error_analysis,subgroup_analysis,counterfactual,perturbations,explanation,tables,r1_tables,visualization}.py` | Complete classification, NLG, CheXbert clinical efficacy, paired bootstrap, and table generation suite |
| `explainability/{attention_capture,rollout,projection,sentence_attribution}.py` | Attention capture, rollout, coordinate projection, sentence-level attribution |
| `safety/{claims,verifiers,reconciler,pipeline}.py` | Stdlib-only claim parser and report verification pipeline |
| `runtime/{config,checkpoints,artifacts,cache,device,budget,logging,lavis_bridge}.py` | Lazy YAML/paths config, atomic checkpoints, external run manifests, cache signatures, LAVIS bridge |

## Legacy Compatibility Shims

All historical import paths (`pretraining/`, `training/`, `mhcac/`, `vision_encoders/`, `biovil_t/`, `stage2/`, `safety/`, `runtime/`, `preporcessing/`, `local_config.py`, `scripts/`) delegate to `src/merit_cxr/`. See [`docs/migrations/path_mapping.md`](../migrations/path_mapping.md).
