# Experiments Index

MERIT-CXR defines four canonical experiment presets under [`configs/experiments/`](../../configs/experiments/):

| Preset | File | Stage 1 | R1 Lateral | Stage 2 Recipe | Handoff Plan |
|---|---|---|---|---|---|
| **(A) Paper Inputs** | [`a_paper_inputs.yaml`](../../configs/experiments/a_paper_inputs.yaml) | OFF (`multi_view: false`) | Off | `paper` prompt, Eq. 22 thresholds, `predicted` train cues, LoRA r=8/a=16, lr=1e-4, 2 ep | [`PLAN-2026-11-30-stage2-paper-repro.md`](../handoff/PLAN-2026-11-30-stage2-paper-repro.md) |
| **(B) OFF + Context** | [`b_off_context.yaml`](../../configs/experiments/b_off_context.yaml) | OFF (`multi_view: false`) | Off | `paper_context` (indication + prior FINDINGS), val cutpoints, `oracle_mix` (80/20), LoRA r=8/a=16, lr=3e-4, 2 ep | [`PLAN-2026-12-01-stage2-off-context.md`](../handoff/PLAN-2026-12-01-stage2-off-context.md) |
| **(C) MERIT-CXR Main** | [`c_r1_context.yaml`](../../configs/experiments/c_r1_context.yaml) | OFF (`multi_view: false`) | **On** (`PL` studies) | Same as (B) + R1 cue override (`--cue-override*`) | [`PLAN-2026-11-27-main-pipeline-eval.md`](../handoff/PLAN-2026-11-27-main-pipeline-eval.md) |
| **View Fusion ON** | [`view_fusion.yaml`](../../configs/experiments/view_fusion.yaml) | ON (`multi_view: true`, MPC 0.02, VC 0.05) | Off | Research ablation (feature-level early multi-view fusion) | [`PLAN-2026-10-24-multi-view-ablation.md`](../handoff/PLAN-2026-10-24-multi-view-ablation.md) |

## Dry-Run Inspection

```bash
python -m merit_cxr train stage2 --config configs/experiments/c_r1_context.yaml --dry-run
python -m merit_cxr train stage1 --config configs/experiments/view_fusion.yaml --phase phase1b --dry-run
```

All historical experiment plans and execution reports are preserved in [`docs/handoff/`](../handoff/).
