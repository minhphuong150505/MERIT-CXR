# MERIT-CXR Full Architecture Refactor Report (`0.1.0` -> `0.2.0`)

Date: 2026-12-05
Branch: `refactor/merit-cxr-architecture` -> merged to `main`

---

## 1. Repository Summary

### Final Top-Level Structure

```text
MERIT-CXR/
├── README.md
├── AGENTS.md
├── CONTRIBUTING.md
├── CHANGELOG.md
├── pyproject.toml
├── Makefile
├── .env.example
├── .gitignore
├── .github/workflows/ci.yml
├── configs/
│   ├── paths.example.yaml
│   ├── data/mimic_cxr.yaml
│   ├── models/{stage1_encoders,stage1_mhcac,lateral_swin_lora,medgemma_qlora}.yaml
│   ├── training/{stage1,lateral,stage2}.yaml
│   ├── inference/{stage1,stage2}.yaml
│   ├── evaluation/{classification,reporting}.yaml
│   └── experiments/{a_paper_inputs,b_off_context,c_r1_context,view_fusion}.yaml
├── environments/{stage1,stage2,chexbert}.lock.txt
├── src/merit_cxr/
│   ├── __init__.py, __main__.py, schemas.py
│   ├── cli/{main,preprocess,train,predict,calibrate,generate,evaluate}.py
│   ├── data/{labels,manifest,validate_manifest,context,dataset,transforms,collate,preprocessing/}.py
│   ├── models/{encoders/,mhcac/,fusion/,meta_former,stage1,lateral,reporting/}.py
│   ├── training/{losses/,grad_cache,stage1/,r1/,stage2/}.py
│   ├── cues/{calibrate,calibrate_runner,rules,build}.py
│   ├── prompts/{builder,templates,paper_templates,policies,schemas,ontology,records,validation}.py
│   ├── inference/{extract_features,precompute_features,classify,generate}.py
│   ├── evaluation/{classification,paper_protocol,nlg,chexbert,chexbert_runner,bootstrap,baselines,view_keys,error_analysis,subgroup_analysis,counterfactual,perturbations,explanation,tables,r1_tables,visualization,config}.py
│   ├── explainability/{attention_capture,rollout,projection,sentence_attribution}.py
│   ├── safety/{claims,verifiers,reconciler,pipeline}.py
│   └── runtime/{config,checkpoints,artifacts,cache,device,budget,logging,lavis_bridge}.py
├── third_party/{README.md,lavis/}
├── scripts/{preflight.sh,run_main_pipeline.sh,run_stage1_phases.sh,...}
├── tests/{unit/,integration/,regression/,smoke/,fixtures/,...}
└── docs/{architecture/,guides/,experiments/,results/,migrations/,archive/,handoff/}
```

### Change Counts (relative to pre-refactor `f171e72`)

- **Files moved / renamed**: 42 (`model/lavis/*` -> `third_party/lavis/*`, preserving 100% verbatim upstream code)
- **Files added**: ~180 (`src/merit_cxr/**`, `configs/**`, `environments/**`, `tests/{unit,integration,regression,smoke,fixtures}/**`, `docs/{architecture,guides,experiments,results,migrations,archive}/**`, `.github/workflows/ci.yml`, `Makefile`, `CONTRIBUTING.md`, `CHANGELOG.md`, `.env.example`, `scripts/{preflight,run_main_pipeline}.sh`)
- **Files deleted**: 19 (2 verified dead modules `mhcac/aggregator.py` and `mhcac/utils.py` + 17 stale tracked `.cpython-37.pyc` bytecode files under `model/lavis/**/__pycache__/`; empty leftover dirs `medgemma_inference/`, `model/pretrained_medgemma/`, `vision_encoders/biovil_t/` removed)
- **Files consolidated / decomposed**:
  - Decomposed the 2,195-LOC `training/train_eval_figure9_llm_variants_200.py` god-file into `models/reporting/medgemma.py`, `prompts/paper_templates.py`, `cues/rules.py`, `inference/extract_features.py`, and `training/stage2/engine.py`.
  - Consolidated `training/run_context.py` + `training/evaluation/schemas.py` into `merit_cxr.schemas`.
  - Consolidated `training/torch_io.py` + `training/trainer/{state,checkpointing}.py` into `merit_cxr.runtime.checkpoints`.
  - Extracted pure R1 prediction-level residual stacking math into `merit_cxr.models.fusion.r1`, cleanly separated from feature-level `merit_cxr.models.fusion.view_fusion` and CLI orchestration (`merit_cxr.training.r1.fit_fusion`).
- **Architectural defects resolved**:
  - Eliminated circular import between `classification_metrics.py` and `threshold_calibration.py` via leaf `merit_cxr.cues.rules`.
  - Eliminated eager import-time `FileNotFoundError` in `local_config.py` (fixed lazy path loading via `merit_cxr.runtime.config`).
  - Eliminated eager optional imports (`bert_score`, `pycocoevalcap`, `matplotlib`) from Stage-2 engine import path.
  - Replaced hardcoded `/mnt/drive1tb/...` defaults in explanation-mask preprocessing and evaluation with env-var / CLI-driven configuration.
  - Anchored `/data/` in `.gitignore` so source/config packages named `data/` are properly tracked while root `/data/` and `eval/**/data/` remain ignored.
  - Preserved full backward compatibility via module-aliasing shims (`docs/migrations/path_mapping.md`).

---

## 2. Before vs. After

| Dimension | Before (`0.1.0`) | After (`0.2.0`) |
|---|---|---|
| **Repository organization** | 12+ scattered root directories (`preporcessing/`, `mhcac/`, `biovil_t/`, `vision_encoders/`, `pretraining/`, `training/`, `stage2/`, `model/lavis/`), not installable (`py-modules = []`) | Standard `src/merit_cxr/` installable Python package (`pip install -e .`), `third_party/lavis/` isolated cleanly |
| **Modularity** | 2,195-LOC `train_eval_figure9_llm_variants_200.py` god-file; business logic inside `scripts/residual_stack.py`, `scripts/lateral_lora_fit.py`, `scripts/generate_stage2_reports.py`; circular import in evaluation/calibration | Clean domain packages (`data`, `models`, `training`, `cues`, `prompts`, `inference`, `evaluation`, `explainability`, `safety`, `runtime`, `cli`), zero circular imports |
| **Configuration management** | Split across `configs/` and `pretraining/configs/`; no presets for Experiments A/B/C/View Fusion; eager `local_config.py` import crash | Hierarchical `configs/{data,models,training,inference,evaluation,experiments}/` with `inherits`, CLI `--override key=value`, lazy `configs/paths.yaml` + `configs/env_config.yaml` |
| **Entry points & Debugging** | 38 standalone scripts with copy-pasted `sys.path.insert` hacks | Unified `python -m merit_cxr` CLI with `--dry-run`, structured logging, explicit exceptions, plus backward-compatible legacy wrappers |
| **Testing** | 1,243 tests; 16 failed on clean CPU checkout (eager `bert_score` & missing `env_config.yaml`) | **1,281 tests** (`unit/`, `integration/`, `regression/`, `smoke/`, `fixtures/` + full legacy suite): **1,268 passed, 0 failed, 13 skipped** (optional deps/GPU) |
| **Code quality (Ruff)** | 402 lint errors across project files | **0 lint errors** (`ruff check .` passes cleanly); CPU CI workflow in `.github/workflows/ci.yml` |
| **Documentation** | 4,642-line `CLAUDE.md` + outdated `AGENTS.md` + flat `docs/` | Concise public `README.md` with Mermaid diagrams & honest caveats, actionable `AGENTS.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, structured `docs/{architecture,guides,experiments,results,migrations,archive}/` |
| **Reproducibility** | Manual output dirs; no standardized run manifest or feature-cache compatibility check | External `runtime/runs/<exp>__<seed>__<run_id>/` with `config.resolved.yaml` & `manifest.json`; `CacheSignature` invalidation; preserved Stage-1 `stage1_cohort_fingerprint` and atomic `CheckpointManager` resume |

---

## 3. Verification

### Baseline (Pre-Refactor at `f171e72`, Python 3.11 CPU venv)

- **Pytest**: `1,243` collected — `1,214 passed`, `16 failed` (`12` eager `bert_score` import failures in `test_cue_contract.py` & `test_generation_stop_tokens.py`; `4` eager `local_config` `FileNotFoundError` in `test_native_independence.py`), `13 skipped`.
- **Ruff (`ruff check .`)**: `402` errors.

### Final (Post-Refactor, Python 3.11 CPU venv with `merit-cxr` installed editable)

- **Pytest (`CUDA_VISIBLE_DEVICES="" pytest tests/ -q`)**: **`1,268 passed, 0 failed, 13 skipped` (`1,281 total`)** in `55s`.
  - New suites (`tests/unit/`, `tests/integration/`, `tests/regression/`, `tests/smoke/`): **38/38 passed**.
  - Stage-1 / Stage-2 native isolation (`tests/test_native_independence.py`): **6/6 passed** (guards both legacy and canonical `merit_cxr` Stage-1 packages).
  - Three-class-only guard (`tests/test_three_class_only.py`): **13/13 passed** (scans `src/merit_cxr` + all legacy & vendored trees).
- **Ruff (`ruff check .`)**: **`0 errors` (`All checks passed!`)**.
- **Privacy guard (`python scripts/check_notebook_privacy.py --all-tracked`)**: **Passed (exit 0)**; diff scan confirmed zero patient identifiers, report text, tokens, or personal paths in refactored code.
- **Documentation link check**: **19 markdown files checked, 0 broken internal links**.
- **Numerical equivalence & checkpoint compatibility**:
  - Verified bit-identical classification aggregates between `merit_cxr.evaluation.classification` and legacy `training.evaluation.classification_metrics` on synthetic fixtures.
  - Verified exact missing-lateral bit-identity (`apply_r1_split`), R1 bounds (`0 <= a_f <= 3`), validation cutpoint/Eq. 22 round-trip, R1 cue override (`off_agreement == 1.0`), atomic `CheckpointManager` save/resume, and `drop_retired_state` legacy checkpoint filtering.

### Verification Limitations (Honest Scope)

- **No GPU, no MIMIC-CXR-JPG dataset, and no gated MedGemma/MedCLIP weights** are present in this local development environment. End-to-end GPU training (`phase1a/1b/1c`, `MedGemma 1.5 4B` QLoRA, `MedCLIP-Swin` LoRA) and full test-split evaluation on real MIMIC-CXR checkpoints were **not** executed here and must be verified on the GPU training host before launching new experiments.
- Optional third-party packages (`bert-score`, `pycocoevalcap`, `f1chexbert`, `bitsandbytes`) were not installed in the lightweight CPU verification venv; tests gated on them (13 tests) cleanly skipped rather than failing.

---

## 4. Git Delivery

- **Original `main` commit hash**: `0e7bc6b` (`Merge branch 'cleanup/r1-main-pipeline': MERIT-CXR acronym updated`)
- **Original working branch (`cleanup/r1-main-pipeline`) commit hash**: `f171e72` (`Stage 2 paper config on OFF + R1 (PAPERR1)`)
- **Refactor branch**: `refactor/merit-cxr-architecture`
- **Commit sequence** (Conventional Commits):
  1. `b24904d` — `Merge branch 'main' into refactor/merit-cxr-architecture`
  2. `0b8f85d` — `refactor: reorganize repository into src package`
  3. `e3fc931` — `refactor: standardize training and inference entry points`
  4. `0b3f9f8` — `test: add regression and integration coverage`
  5. `b367718` — `ci: configure automated code quality checks`
  6. `9222036` — `refactor: track src/merit_cxr/data, configs/data, and third_party/lavis/data`
  7. `3013707` — `chore: untrack bytecode caches and anchor /data/ in .gitignore`
  8. *(final docs commit on this branch)* — `docs: restructure research documentation`
- **Rollback instructions**:
  - To inspect pre-refactor `main`: `git checkout 0e7bc6b`
  - To inspect pre-refactor `cleanup/r1-main-pipeline`: `git checkout f171e72`
  - To safely revert the merge on `main` without rewriting history: `git revert -m 1 <merge_commit_hash>`

---

## 5. Remaining Technical Debt & Follow-Up Recommendations

1. **Host GPU smoke verification**: On the training host (`ssh phuong@100.116.167.90`), pull `main`, install `pip install --no-deps --no-build-isolation -e .` inside `~/.venvs/meta-cxr-stage1-311`, and run one evaluate-only pass on OFF val predictions and a 20-study Stage-2 generation check to re-confirm bit-identical GPU outputs against stored artifacts.
2. **Legacy shim sunset**: Legacy root wrappers (`preporcessing/`, `training/train_eval_figure9_llm_variants_200.py`, `mhcac/`, `vision_encoders/`, `stage2/`) are kept for backward compatibility in `0.2.0`; once all host runbooks and `struct/` references migrate to `merit_cxr.*`, consider deprecating them in `0.3.0`.
3. **Gradual Pyright strictness**: `[tool.pyright]` is configured in `basic` mode on `src/merit_cxr`; adding Pyright to `.github/workflows/ci.yml` once `torch`/stub types are pinned will strengthen static type guarantees.
4. **Update `struct/` index**: Historical `struct/project/` docs remain preserved as an archive; regenerate or retire them in a dedicated docs cleanup once the `0.2.0` layout is settled on the training host.
