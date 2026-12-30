# Changelog

All notable changes to **MERIT-CXR** are documented in this file.

## [Unreleased]

### Live demo: optional external image review

- `MERIT_EXTERNAL_IMAGE_REVIEW=0` on the GPU service switches the Sonnet image review off (default stays on). Local view
  and orientation guards still run; `/readyz` and `/api/status` report a local review and the consent text says so.

### Live demo access control (PhysioNet DUA, HAI-DEF)

- **Invite-only live demo**: `demo/api` gates `/api/analyze` and `/api/explain` behind per-person invite codes
  (`python -m app.invites create|list|revoke`; Redis keeps only an HMAC-SHA256 of each code) and signed 8-hour
  `HttpOnly`/`Secure`/`SameSite=Strict` session cookies (`/api/session`), with per-IP and global rate limits and usage
  counted per invite label. Remote mode now requires `MERIT_SESSION_SECRET` and `MERIT_INVITE_PEPPER`.
- **Research-use terms**: `/demo/live` asks for an invite code, then a terms dialog linking the HAI-DEF Terms of Use and
  Prohibited Use Policy; the session records the terms version and consent time. Public pages no longer promote the
  live demo, apart from a small "Have an invite code?" link.
- **Marked output**: "RESEARCH OUTPUT – NOT FOR CLINICAL USE" on live findings tables and reports, burnt server-side into
  every Grad-CAM PNG; generated reports cannot be selected.
- **Named image review**: the GPU service reads `MERIT_IMAGE_REVIEW_PROVIDER`, refuses to go live without it, and reports
  it through `/readyz` -> `/api/status` into the consent text. `/api/status` no longer depends on, or reveals, the
  inference URL.
- **Same-origin API**: `demo/web` rewrites `/api/*` to `MERIT_API_ORIGIN` (replaces `NEXT_PUBLIC_API_BASE_URL`).

### Explainable AI (XAI) — Live Inference, API, GPU Service & Frontend

- **Stage-1 Class-Specific Grad-CAM**: Added three-class target margin objective ($S_c = z_c - \max_{j \neq c} z_j$) in `merit_cxr.models.mhcac.explanation`, exact `PadToSquareGeometry` inverse projection for MedCLIP-Swin in `merit_cxr.explainability.projection`, and on-demand frontal MHCAC & lateral Swin-LoRA Grad-CAM in `merit_cxr.explainability.stage1_gradcam` with strict hook/state restoration and zero prediction mutation.
- **R1 Fusion Impact**: Added `merit_cxr.explainability.r1_impact` and wired exact frontal OFF, lateral expert, and R1 fused three-class probabilities + per-class deltas into `UploadedStudyModel.predict_with_details` and `POST /api/analyze` when a lateral radiograph is provided.
- **Stage-2 Sentence Alignment & Q-Former Cross-Attention**: Added stdlib `merit_cxr.explainability.report_alignment` (CheXpert-14 vs extended taxonomy, clause-aware polarity, Consistent/Inconsistent/Not verifiable alignment) and `merit_cxr.explainability.qformer_attribution` (hook-based Q-Former cross-attention capture and soft-token → visual-patch → original X-ray mapping, kept disabled in UI pending GPU sanity gates).
- **Backend & GPU Service**: Added authenticated `POST /explain` on `live_server.py` and `POST /api/explain` on `demo/api` with finding/3-class/view validation, external review consent preservation, filename stripping, compact RGBA PNG encoding, GPU single-flight lock, and separate Redis quota (`MERIT_EXPLAIN_QUOTA_PER_MINUTE`).
- **Live Inference Frontend**: Added interactive finding selection in `FindingsTable`, Canvas-based `HeatmapViewer` (Original / Heatmap / Overlay modes, opacity slider, Frontal / Lateral tabs, aspect-ratio preservation, client-side caching & AbortController), `FindingExplanation` metadata, `R1ImpactPanel`, and `ReportAttribution` sentence explorer. Illustrative cases explicitly show no fabricated XAI.
- **Benchmarking & Docs**: Added `scripts/benchmark_live_xai.py` (invariance, image-substitution & weight-randomization sanity checks, VRAM/latency harness) and `docs/guides/xai.md`.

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
- Structured documentation under `docs/architecture/`, `docs/guides/`, `docs/experiments/`, `docs/results/`, and `docs/migrations/` (including `path_mapping.md` and `refactor_report.md`).
- Added `Makefile`, `.env.example`, `CONTRIBUTING.md`, and CPU GitHub Actions CI workflow (`.github/workflows/ci.yml`).
- Resolved all 402 baseline Ruff lint violations across project-managed source files.

## [0.1.0] - 2026-12-04

- Initial public MERIT-CXR release (D-029 / D-030 / D-031): Stage-1 OFF + prediction-level R1 lateral expert + Stage-2 MedGemma 1.5 4B QLoRA with clinical indication and temporal prior FINDINGS context.
