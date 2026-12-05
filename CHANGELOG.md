# Changelog

All notable changes to **MERIT-CXR** are documented in this file.

## [0.2.0] - 2026-12-05

### Architecture & Refactoring

- Reorganized the repository into an installable `src/merit_cxr/` Python package (`pip install -e .`) with clean separation across `cli/`, `data/`, `models/`, `training/`, `inference/`, `cues/`, `prompts/`, `evaluation/`, `explainability/`, `safety/`, and `runtime/`.
- Moved the vendored Salesforce LAVIS fork from `model/lavis/` to `third_party/lavis/` (preserving upstream BSD-3-Clause attribution and zero style diffs) with a lightweight `model` import compatibility bridge.
- Decomposed the 2,195-line `training/train_eval_figure9_llm_variants_200.py` monolith into focused modules (`merit_cxr.models.reporting.medgemma`, `merit_cxr.prompts.paper_templates`, `merit_cxr.cues.rules`, `merit_cxr.inference.extract_features`, `merit_cxr.training.stage2.engine`).
- Extracted pure prediction-level R1 residual stacking math into `merit_cxr.models.fusion.r1`, cleanly separated from feature-level `merit_cxr.models.fusion.view_fusion`.
- Eliminated the circular import between `classification_metrics.py` and `threshold_calibration.py` by isolating pure three-class decision and cue rules into `merit_cxr.cues.rules`.
- Removed unused dead code (`mhcac/aggregator.py`, `mhcac/utils.py`, stale empty directories).
- Replaced hardcoded `/mnt/drive1tb/...` defaults in explanation mask preprocessing and evaluation with environment-variable / CLI-driven configuration.

### Unified CLI, Configuration & Experiment Management

- Added unified CLI (`python -m merit_cxr` / `merit-cxr`) supporting `preprocess`, `train {stage1,lateral,stage2}`, `predict`, `calibrate`, `generate`, and `evaluate {classification,reporting,r1-table,chexbert}` with `--config`, `--override key=value`, `--runtime-dir`, and `--dry-run`.
- Preserved backward-compatible module shims and legacy script entry points for all existing runbooks, notebooks, checkpoints, and tests.
- Organized hierarchical YAML configs under `configs/` (`paths.example.yaml`, `data/`, `models/`, `training/`, `inference/`, `evaluation/`) and added exact experiment presets for Experiments A (`a_paper_inputs.yaml`), B (`b_off_context.yaml`), C (`c_r1_context.yaml`), and View Fusion (`view_fusion.yaml`).
- Added standardized external runtime workspace management (`merit_cxr.runtime.artifacts`) writing `config.resolved.yaml` and `manifest.json` per run, plus feature-cache compatibility validation (`merit_cxr.runtime.cache`).
- Split dependency lock files into `environments/{stage1,stage2,chexbert}.lock.txt`.

### Bug Fixes Verified by Tests

- Made `local_config.py` and `merit_cxr.runtime.config` resolve private machine paths lazily instead of crashing at import time when `configs/env_config.yaml` is absent (resolving the 4 baseline failures in `tests/test_native_independence.py`).
- Made optional NLG dependencies (`bert_score`, `pycocoevalcap`, `matplotlib`) lazy inside `compute_nlg` / `plot_family` instead of failing at module import (resolving the 12 baseline failures in `tests/test_cue_contract.py` and `tests/test_generation_stop_tokens.py`).

### Documentation, Tooling & CI

- Rewrote `README.md` and `AGENTS.md` to reflect the clean MERIT-CXR package layout, unified CLI, research invariants, and developer/AI-agent workflows.
- Structured documentation under `docs/architecture/`, `docs/guides/`, `docs/experiments/`, `docs/results/`, and `docs/migrations/` (including `PATH_MAPPING.md` and `REFACTOR_REPORT.md`).
- Added `Makefile`, `.env.example`, `CONTRIBUTING.md`, and CPU GitHub Actions CI workflow (`.github/workflows/ci.yml`).
- Resolved all 402 baseline Ruff lint violations across project-managed source files.

## [0.1.0] - 2026-12-04

- Initial public MERIT-CXR release (D-029 / D-030 / D-031): Stage-1 OFF + prediction-level R1 lateral expert + Stage-2 MedGemma 1.5 4B QLoRA with clinical indication and temporal prior FINDINGS context.
