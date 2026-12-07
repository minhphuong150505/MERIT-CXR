# AGENTS.md — AI Coding Agent Guide for MERIT-CXR

Practical engineering contract for coding agents working in **MERIT-CXR**.
For full experiment history and host-specific run notes, see `CLAUDE.md` (historical archive) and `docs/`.

---

## 1. Project Objective

**MERIT-CXR** (*Multi-view Expert-token Reporting with Indication and Temporal context*) extends [META-CXR](https://doi.org/10.1109/ACCESS.2025.3606961) (IEEE Access, 2025) on MIMIC-CXR-JPG for:

1. **Stage 1**: 14-finding, **three-class** (`Negative / Positive / Uncertain`) chest X-ray abnormality classification + 32 META-Former visual tokens (`BioViL-T` + `PubMedCLIP` + `MedCLIP-Swin` -> `SharedVisualTokenProjector` -> `META-Former` & `MHCAC`).
2. **R1 Lateral Expert**: Separate `MedCLIP-Swin + LoRA` lateral expert fused at the **prediction (output) level** via log-probability residual stacking (`z_f = log p_f^OFF + a_f log p_f^lateral + b_f`, `0 <= a_f <= 3`) for paired frontal+lateral (`PL`) studies only.
3. **Stage 2**: `MedGemma 1.5 4B` (4-bit NF4 + QLoRA) generating the `FINDINGS` section from 32 projected visual tokens, calibrated abnormality cues, clinical indication, and prior `FINDINGS`.

---

## 2. Architecture & Directory Responsibilities

| Path | Responsibility |
|---|---|
| `src/merit_cxr/schemas.py` | Shared domain schemas (`CHEXPERT_FINDINGS`, `CLASS_NAMES`, `Stage1Context`, `ClassificationPredictions`, `GenerationRecord`). Torch/LAVIS-free. |
| `src/merit_cxr/cli/` | Unified CLI (`python -m merit_cxr` / `merit-cxr`). Arg parsing, config loading, validation, and dispatch **only** — no model/training/metric logic. |
| `src/merit_cxr/data/` | CheXpert labels, study manifests, clinical/temporal context extraction, vision transforms, MIMIC-CXR preprocessing (`data/preprocessing/`). |
| `src/merit_cxr/models/` | Neural architectures: `encoders/` (BioViL-T, PubMedCLIP, MedCLIP-Swin, RadDINO, LoRA), `mhcac/` (6-layer MHCAC), `fusion/` (`r1.py` prediction-level vs `view_fusion.py` feature-level), `meta_former.py`, `stage1.py`, `lateral.py`, `reporting/` (`medgemma.py`, `projector.py`, `capabilities.py`). |
| `src/merit_cxr/training/` | Stage-1 3-phase trainer & losses (`stage1/`, `losses/`, `grad_cache.py`), R1 expert & residual stacker (`r1/`), Stage-2 MedGemma QLoRA trainer & oracle-mix cue sampling (`stage2/`). |
| `src/merit_cxr/cues/` | Validation threshold/cutpoint calibration (`calibrate.py`), leaf 3-class cue rules (`rules.py`), R1 cue override recipes (`build.py`). |
| `src/merit_cxr/prompts/` | Stdlib-only prompt schemas, policies, v2 `PromptBuilder`, and paper/context templates (`paper_templates.py`). |
| `src/merit_cxr/inference/` | Feature precompute & Stage-1 record extraction (`extract_features.py`), Stage-1/R1 classification (`classify.py`), Stage-2 report generation (`generate.py`) and authenticated single-study GPU inference (`live*.py`, `view_guard.py`). |
| `src/merit_cxr/evaluation/` | 3-class paper-protocol metrics (`classification.py`), Table 3/4 helpers (`paper_protocol.py`), NLG (`nlg.py`), CheXbert CE (`chexbert.py`), bootstrap, error/subgroup analysis, tables. |
| `src/merit_cxr/explainability/` | Stage-1 & lateral class-specific Grad-CAM (`stage1_gradcam.py`), R1 fusion impact (`r1_impact.py`), sentence-level report alignment (`report_alignment.py`), Q-Former cross-attention mapping (`qformer_attribution.py`), attention capture, rollout, coordinate projection (`projection.py`), sentence attribution. |
| `src/merit_cxr/safety/` | Stdlib-only claim parsing, verification, reconciliation. |
| `src/merit_cxr/runtime/` | Lazy path/YAML config (`config.py`), atomic checkpoints & resume (`checkpoints.py`), external run workspaces & manifests (`artifacts.py`), cache signatures (`cache.py`), device/budget/logging, and isolated `lavis_bridge.py`. |
| `third_party/lavis/` | Vendored Salesforce LAVIS fork (BSD-3-Clause). **Do not reformat.** |
| `configs/` | Hierarchical configs (`paths.example.yaml`, `data/`, `models/`, `training/`, `inference/`, `evaluation/`, `experiments/{a_paper_inputs,b_off_context,c_r1_context,view_fusion}.yaml`, tracked cutpoints & Eq. 22 files). |
| `scripts/` | Shell launchers (`preflight.sh`, `run_main_pipeline.sh`, `run_stage1_phases.sh`) and backward-compatible CLI wrappers/diagnostics. |
| `tests/` | `unit/`, `integration/`, `regression/`, `smoke/`, `fixtures/` + legacy regression tests (all synthetic, CPU-runnable). |

---

## 3. Dependency Boundaries (Enforced by Tests)

1. **Stage-1 / Stage-2 isolation** (`tests/test_native_independence.py`): Stage-2 native modules (`medgemma_direct`, `merit_cxr.training.stage2.{trainer,engine,utils}`, `merit_cxr.models.reporting.medgemma`, `merit_cxr.data.manifest`) MUST NEVER import `third_party.lavis`, `model.lavis`, `merit_cxr.runtime.lavis_bridge`, `merit_cxr.models.{stage1,mhcac,encoders}`, `mhcac`, `biovil_t`, or `vision_encoders` at module scope. All Stage-1 access is lazy via `merit_cxr.models.stage1`.
2. **Acyclic metrics & cues** (`tests/regression/test_research_invariants.py`):
   `schemas` -> `cues.rules` -> `evaluation.classification` -> `cues.calibrate`. Never import `cues.calibrate` from `evaluation.classification`.
3. **Stdlib-only core**: `merit_cxr.prompts`, `merit_cxr.safety`, and `merit_cxr.training.stage2.pipeline_modes` must stay torch-free.
4. **Lazy optional dependencies**: `bert_score`, `pycocoevalcap`, `matplotlib`, `bitsandbytes`, `f1chexbert`, and private `configs/paths.yaml` / `configs/env_config.yaml` must load lazily, never failing module imports.

---

## 4. Non-Negotiable Research Invariants

- **Three classes, never binary (D-023)**: Every finding is `Negative (0) / Positive (1) / Uncertain (2)`. Never reintroduce binary mention gates, uncertain-folding policies, or positive-only F1 headlines (`tests/test_three_class_only.py`).
- **Stage-1 scoring is argmax (D-030)**: Paper-protocol weighted P/R/F1 (14 findings), F1-5, and one-vs-rest AUROC. Validation cutpoints feed Stage-2 cues only.
- **R1 != View Fusion**: R1 (`models/fusion/r1.py`) is output-level residual stacking on PL studies (non-PL studies stay bit-identical to OFF). View Fusion (`models/fusion/view_fusion.py`) is feature-level multi-view fusion inside Stage 1.
- **No test-set leakage**: Fit thresholds, cutpoints, R1 weights, and select checkpoints strictly on validation. Never pass ground-truth labels into inference.
- **Checkpoint & cache compatibility**: Do not rename `Blip2Qformer` / `MHCAC` `state_dict` keys or break `stage1_cohort_fingerprint` / `drop_retired_state` / `CheckpointManager` resume format.

---

## 5. Where to Edit When...

| Task | Canonical Location |
|---|---|
| Swap or add a vision encoder | `src/merit_cxr/models/encoders/` (`shared_tokens.py`, `stream_adapter.py`, encoder module) + `configs/models/stage1_encoders.yaml` + `third_party/lavis/models/blip2_models/blip2_qformer.py` |
| Swap or modify the Stage-2 LLM | `src/merit_cxr/models/reporting/medgemma.py`, `projector.py`, `capabilities.py` + `configs/models/medgemma_qlora.yaml` |
| Modify prompts or templates | `src/merit_cxr/prompts/paper_templates.py` (paper / `paper_context`) or `src/merit_cxr/prompts/{templates,policies,builder}.py` (v2 prompt) |
| Modify Stage-1 losses | `src/merit_cxr/training/losses/stage1_losses.py` + `src/merit_cxr/training/grad_cache.py` |
| Add a new experiment preset | `configs/experiments/<name>.yaml` (inheriting from `configs/training/` and `configs/evaluation/`) |
| Modify evaluation protocol or tables | `src/merit_cxr/evaluation/{classification,nlg,chexbert,bootstrap,tables,r1_tables}.py` |
| Debug cache or checkpoint issues | `src/merit_cxr/runtime/{cache,checkpoints,artifacts}.py`, `src/merit_cxr/models/stage1.py`, `src/merit_cxr/training/stage1/retired_keys.py` |

---

## 6. Commands

```bash
# Editable install (lightweight, CPU-safe)
python -m pip install --no-deps --no-build-isolation -e .

# Lint (must be 0 errors)
ruff check .

# Full CPU test suite (no GPU or MIMIC-CXR required)
CUDA_VISIBLE_DEVICES="" pytest tests/ -q

# Focused suites
CUDA_VISIBLE_DEVICES="" pytest tests/unit/ tests/integration/ tests/regression/ tests/smoke/ -q

# Privacy guard
python scripts/check_notebook_privacy.py --all-tracked

# Unified CLI dry-run check
python -m merit_cxr train stage2 --config configs/experiments/c_r1_context.yaml --dry-run
```

---

## 7. Data Privacy & Security Rules

MIMIC-CXR is PhysioNet credentialed data and this repository remote is public. **NEVER** commit, print, or paste:
- Patient data, radiographs, raw clinical report text, `subject_id` / `study_id` / `dicom_id`, real image paths.
- Split CSVs, `*.npy`, `*.npz`, `*.jsonl`, checkpoints (`*.pth`, `*.pt`, `*.safetensors`), or private `configs/paths.yaml` / `configs/env_config.yaml`.
- API keys, Hugging Face tokens, W&B keys, or personal paths (`/home/<user>`, `/mnt/...`).
- Keep the notebook privacy pre-commit hook enabled. Use synthetic fixtures only in `tests/`.

---

For public uploads, local modality, view and orientation checks run before the consented Sonnet review. Live inference returns the model draft after validating the response structure. Keep credentialed datasets on approved infrastructure. Exercise the external review using synthetic HTTP fixtures or reproducible smoke tests with publicly shareable inputs.

## 8. Git Workflow & Definition of Done

- Work on a scoped feature/refactor branch; use Conventional Commits (`feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `ci:`).
- Never rewrite history (`--force`, `reset --hard`, `clean -fdx`).
- **Definition of Done**:
  1. New/changed behavior has synthetic CPU tests under `tests/`.
  2. `ruff check .` passes with 0 errors.
  3. `CUDA_VISIBLE_DEVICES="" pytest tests/ -q` passes with 0 regressions.
  4. `python scripts/check_notebook_privacy.py --all-tracked` and `git diff` confirm zero restricted MIMIC data or secrets.
  5. Docs (`README.md`, `AGENTS.md`, `docs/`) updated to match code changes.
