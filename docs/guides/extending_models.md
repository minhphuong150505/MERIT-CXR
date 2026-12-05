# Extending Models & Experiments

## Adding or Replacing a Stage-1 Vision Encoder

1. Implement the encoder wrapper under `src/merit_cxr/models/encoders/<name>.py` returning `(B, P, D)` visual tokens.
2. Add any encoder-specific deterministic image transform in `src/merit_cxr/data/transforms.py`.
3. Register its canonical stream name and projection dimension in `src/merit_cxr/models/encoders/shared_tokens.py` (`CANONICAL_STREAM_ORDER`, `SharedVisualTokenProjector`).
4. Wire the toggle under `model.encoders.<name>` in `third_party/lavis/models/blip2_models/blip2_qformer.py` and document it in `configs/models/stage1_encoders.yaml`.
5. Add synthetic tensor-shape and feature-mask unit tests under `tests/unit/`.

## Adding or Replacing the Stage-2 LLM

1. Implement or extend the wrapper in `src/merit_cxr/models/reporting/` (`medgemma.py`, `projector.py`, `capabilities.py`).
2. Keep visual-token injection explicitly validated per row (`SoftTokenEmbeddingWrapper`) so misaligned soft tokens fail closed rather than training silently on wrong studies.
3. Keep `medgemma_direct` completely free of Stage-1/LAVIS imports (`tests/test_native_independence.py`).
4. Add a model YAML under `configs/models/<llm>.yaml`.

## Adding a New Experiment Preset

1. Create `configs/experiments/<my_experiment>.yaml` using `inherits:` from `configs/training/` and `configs/evaluation/`.
2. Pre-register the reading rule and evaluation metric before touching the test split.
3. Validate with `python -m merit_cxr train stage2 --config configs/experiments/<my_experiment>.yaml --dry-run` and add a config regression assertion in `tests/regression/test_research_invariants.py`.
