# Contributing to MERIT-CXR

Thank you for your interest in contributing to **MERIT-CXR**. This project is an open-source medical AI research repository built on [META-CXR](https://doi.org/10.1109/ACCESS.2025.3606961) (IEEE Access, 2025). Every contribution must uphold strict scientific reproducibility and PhysioNet data-privacy rules.

## Non-Negotiable Rules

1. **Three classes, never binary (D-023)**: Every CheXpert finding is modeled and evaluated as `Negative (0) / Positive (1) / Uncertain (2)`. Do not introduce binary mention gates, uncertain-folding policies, or positive-only F1 headlines. `tests/test_three_class_only.py` enforces this.
2. **MIMIC-CXR privacy**: Never commit patient data, radiographs, raw report text, `subject_id` / `study_id` / `dicom_id`, split CSVs, `.npz` / `.npy` feature caches, checkpoints, LoRA adapters, `.jsonl` predictions, API keys, or Hugging Face tokens. Use synthetic fixtures only in `tests/`.
3. **No test-set leakage**: Never fit thresholds, cutpoints, R1 parameters, or hyperparameters on the test split. Select checkpoints and fit calibration strictly on validation.
4. **Separate R1 from View Fusion**: Prediction-level residual stacking (`merit_cxr.models.fusion.r1`) and feature-level multi-view fusion (`merit_cxr.models.fusion.view_fusion`) are distinct architectures and must not be conflated.
5. **Stage-1 / Stage-2 isolation**: `medgemma_direct` must remain importable without LAVIS or Stage-1 vision encoders (`tests/test_native_independence.py`).
6. **Do not reformat third-party code**: Keep `third_party/lavis/` and `src/merit_cxr/models/encoders/biovil_t/` free of style-only diffs.

## Development Workflow

```bash
# Install package in editable mode
python -m pip install --no-deps --no-build-isolation -e .

# Run lint, privacy guard, and full CPU test suite
make check
```

## Pull Request Checklist

- [ ] Tests added/updated under `tests/unit/`, `tests/integration/`, `tests/regression/`, or `tests/smoke/` using synthetic fixtures only.
- [ ] `ruff check .` passes with zero errors.
- [ ] `python scripts/check_notebook_privacy.py --all-tracked` passes cleanly.
- [ ] `CUDA_VISIBLE_DEVICES="" pytest tests/ -q` passes with zero regressions.
- [ ] Documentation (`README.md`, `AGENTS.md`, `docs/`) updated for any architectural or CLI change.
- [ ] Commit messages follow Conventional Commits (`feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `ci:`).
