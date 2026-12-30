# Published Research Results Index

All published MERIT-CXR results remain unchanged and reproducible from the tracked artifacts and handoff reports below.

## Detailed Reports

- **Stage 1 (Argmax Paper Protocol, Test `n = 3,269`)**: [`docs/results/stage1_argmax_report_2026-11-27.md`](stage1_argmax_report_2026-11-27.md)
- **Paper Comparison (META-CXR vs. MERIT-CXR)**: [`docs/results/paper_comparison.md`](paper_comparison.md)
- **Main Pipeline (Experiment C — OFF + R1 + Stage-2 Context)**: [`docs/handoff/plan-2026-11-27-main-pipeline-eval.md`](../handoff/plan-2026-11-27-main-pipeline-eval.md)
- **Paper Input Reproduction (Experiment A)**: [`docs/handoff/plan-2026-11-30-stage2-paper-repro.md`](../handoff/plan-2026-11-30-stage2-paper-repro.md)
- **Stage-2 Context Ablation without R1 (Experiment B — OFFCTX)**: [`docs/handoff/plan-2026-12-01-stage2-off-context.md`](../handoff/plan-2026-12-01-stage2-off-context.md)
- **Reviewer-response experiments, 2026-12-20 to 12-28 (Stage-2 bundle split B1/B2, Stage-2 seed 17, Stage-1 OFF 3 seeds, patient bootstrap, copy baseline, D2 on test)**: [`docs/results/review_experiments_2026-12-30.md`](review_experiments_2026-12-30.md)
- **Seed Noise Bands**:
  - Stage 1 pilot seed noise: [`docs/handoff/plan-2026-10-26-pilot-seed-noise.md`](../handoff/plan-2026-10-26-pilot-seed-noise.md)
  - Stage 2 seed noise (`BERTScore NB = 0.0054`, `CheXbert micro F1-14 NB = 0.0192`): [`docs/handoff/plan-2026-10-26-stage2-seed-noise.md`](../handoff/plan-2026-10-26-stage2-seed-noise.md)
- **Tracked Validation Calibration Artifacts**:
  - OFF cutpoints: [`configs/stage1_cutpoints/run_20261024_nomv.json`](../../configs/stage1_cutpoints/run_20261024_nomv.json)
  - OFF Eq. 22 thresholds: [`configs/stage1_thresholds_eq22/run_20261024_nomv.json`](../../configs/stage1_thresholds_eq22/run_20261024_nomv.json)
  - View-Fusion ON cutpoints (comparison): [`configs/stage1_cutpoints/run_20261005_paper.json`](../../configs/stage1_cutpoints/run_20261005_paper.json)
