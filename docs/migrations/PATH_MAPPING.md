# Path & CLI Migration Mapping (`0.1.0` -> `0.2.0`)

Every legacy module path and script entry point below remains functional as a thin compatibility wrapper in `0.2.0` (marked deprecated for new code). Migrate scripts and notebooks to the canonical `merit_cxr` imports and unified CLI.

## Module Path Mapping

| Legacy Path (`0.1.0`) | Canonical Path (`0.2.0`) | Notes |
|---|---|---|
| `local_config.py` | `src/merit_cxr/runtime/config.py` | Lazy path loading; `local_config` kept as lazy wrapper |
| `model/lavis/` | `third_party/lavis/` | Vendored upstream LAVIS (untouched style); `model/__init__.py` bridges `model.lavis` |
| `biovil_t/` | `src/merit_cxr/models/encoders/biovil_t/` | Leaf shims kept in `biovil_t/` |
| `vision_encoders/pubmedclip/preprocess.py` | `src/merit_cxr/data/transforms.py` | Shim preserved |
| `vision_encoders/pubmedclip/pubmed_clip.py` | `src/merit_cxr/models/encoders/pubmedclip.py` | Shim preserved |
| `vision_encoders/swin/{medclip_swin,swin_encoder}.py` | `src/merit_cxr/models/encoders/{medclip_swin,swin}.py` | Shims preserved |
| `vision_encoders/rad_dino/rad_dino_encoder.py` | `src/merit_cxr/models/encoders/rad_dino.py` | Shim preserved |
| `vision_encoders/{biovil_tokens,feature_mask,lora,shared_visual_tokens,stream_adapter}.py` | `src/merit_cxr/models/encoders/{biovil_tokens,feature_mask,lora,shared_tokens,stream_adapter}.py` | Shims preserved |
| `mhcac/mhcac_12.py` | `src/merit_cxr/models/mhcac/classifier.py` | Shim preserved |
| `mhcac/explanation.py` | `src/merit_cxr/models/mhcac/explanation.py` | Shim preserved |
| `mhcac/view_fusion.py` | `src/merit_cxr/models/fusion/view_fusion.py` | Feature-level multi-view fusion |
| `mhcac/loss.py` | `src/merit_cxr/training/losses/stage1_losses.py` | Shim preserved |
| `mhcac/aggregator.py`, `mhcac/utils.py` | *(removed — dead code, 0 callers, 0 tests)* | Replaced by `merit_cxr.evaluation.classification` |
| `preporcessing/mimic_report_parser.py` | `src/merit_cxr/data/preprocessing/report_parser.py` | Typo fixed in canonical package; shim preserved |
| `preporcessing/preprocess_mimic_cxr.py` | `src/merit_cxr/data/preprocessing/mimic_cxr.py` | Shim preserved |
| `preporcessing/build_explanation_masks.py` | `src/merit_cxr/data/preprocessing/explanation_masks.py` | Hardcoded `/mnt/drive1tb` removed; env/CLI driven |
| `pretraining/{train,phases,retired_keys,itc_gate}.py` | `src/merit_cxr/training/stage1/{trainer,phases,retired_keys,itc_gate}.py` | Shims preserved |
| `pretraining/precompute_features.py` | `src/merit_cxr/inference/precompute_features.py` | Shim preserved; facade in `inference/extract_features.py` |
| `training/stage1/lavis_loader.py` | `src/merit_cxr/models/stage1.py` | Isolated LAVIS loader via `runtime/lavis_bridge.py` |
| `training/medgemma/{capabilities,soft_tokens}.py` | `src/merit_cxr/models/reporting/{capabilities,projector}.py` | Shims preserved |
| `training/train_eval_figure9_llm_variants_200.py` | Split across `models/reporting/medgemma.py`, `prompts/paper_templates.py`, `cues/rules.py`, `training/stage2/engine.py` | Legacy god-file decomposed; shim preserved with lazy optional imports |
| `training/run_medgemma_qlora.py` | `src/merit_cxr/training/stage2/trainer.py` | Shim preserved |
| `training/pipeline_modes.py`, `training/stage2_utils.py` | `src/merit_cxr/training/stage2/{pipeline_modes,utils}.py` | Shims preserved |
| `training/run_context.py`, `training/evaluation/schemas.py` | `src/merit_cxr/schemas.py` | Unified core domain schemas |
| `training/torch_io.py`, `training/trainer/{state,checkpointing}.py` | `src/merit_cxr/runtime/checkpoints.py` | Shims preserved |
| `training/dataio/{manifest,validate_manifest,study_context}.py` | `src/merit_cxr/data/{manifest,validate_manifest,context}.py` | Shims preserved |
| `training/dataio/oracle_cues.py` | `src/merit_cxr/training/stage2/cue_sampling.py` | Shim preserved |
| `training/dataio/cue_override.py` | `src/merit_cxr/cues/build.py` | Shim preserved |
| `training/evaluation/threshold_calibration.py` | `src/merit_cxr/cues/calibrate.py` + `src/merit_cxr/cues/rules.py` | Breaks circular import with `classification.py` |
| `training/evaluation/*` | `src/merit_cxr/evaluation/*` | Shims preserved |
| `training/explainability/*` | `src/merit_cxr/explainability/*` | Shims preserved |
| `stage2/prompts/*` | `src/merit_cxr/prompts/*` | Shims preserved |
| `safety/*` | `src/merit_cxr/safety/*` | Shims preserved |
| `runtime/{device,budget}.py` | `src/merit_cxr/runtime/{device,budget}.py` | Shims preserved |
| `scripts/residual_stack.py` | `src/merit_cxr/models/fusion/r1.py` + `src/merit_cxr/training/r1/fit_fusion.py` | Pure R1 math separated from CLI runner |
| `scripts/lateral_lora_fit.py` | `src/merit_cxr/models/lateral.py` + `src/merit_cxr/training/r1/train_expert.py` | Shim preserved |
| `scripts/generate_stage2_reports.py` | `src/merit_cxr/inference/generate.py` | Shim preserved |
| `scripts/calibrate_thresholds.py` | `src/merit_cxr/cues/calibrate_runner.py` | Shim preserved |
| `scripts/evaluate_stage1.py`, `scripts/evaluate_stage2.py`, `scripts/r1_stage1_table.py`, `scripts/score_ce_chexbert.py` | `src/merit_cxr/evaluation/{stage1_runner,stage2_runner,r1_tables,chexbert_runner}.py` | Shims preserved |

## CLI Command Migration

| Legacy Command (Deprecated Compatibility Wrapper) | Unified CLI (`0.2.0`) |
|---|---|
| `python preporcessing/preprocess_mimic_cxr.py ...` | `python -m merit_cxr preprocess -- ...` |
| `python -m training.dataio.validate_manifest ...` | `python -m merit_cxr preprocess --validate-only -- ...` |
| `python -m pretraining.train --cfg-path ... --options ...` | `python -m merit_cxr train stage1 --config <yaml> --phase <1a\|1b\|1c>` |
| `python scripts/lateral_lora_fit.py ...` | `python -m merit_cxr train lateral --config configs/training/lateral.yaml --step expert -- ...` |
| `python scripts/residual_stack.py ...` | `python -m merit_cxr train lateral --config configs/training/lateral.yaml --step fit-fusion -- ...` |
| `python training/run_medgemma_qlora.py ...` | `python -m merit_cxr train stage2 --config configs/experiments/<preset>.yaml` |
| `python -m pretraining.precompute_features ...` | `python -m merit_cxr predict --config configs/inference/stage1.yaml --mode extract-features -- ...` |
| `python scripts/calibrate_thresholds.py ...` | `python -m merit_cxr calibrate -- ...` |
| `python scripts/generate_stage2_reports.py ...` | `python -m merit_cxr generate --config configs/experiments/<preset>.yaml -- ...` |
| `python scripts/evaluate_stage1.py ...` | `python -m merit_cxr evaluate classification -- ...` |
| `python scripts/evaluate_stage2.py ...` | `python -m merit_cxr evaluate reporting -- ...` |
| `python scripts/r1_stage1_table.py ...` | `python -m merit_cxr evaluate r1-table -- ...` |
| `python scripts/score_ce_chexbert.py ...` | `python -m merit_cxr evaluate chexbert -- ...` |
