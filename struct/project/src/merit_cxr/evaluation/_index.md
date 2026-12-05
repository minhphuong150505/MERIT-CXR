# `src/merit_cxr/evaluation/`
> Cây gói `merit_cxr` từ 0.2.0 (refactor 2026-12-05, quyết định [D-032](../../../_meta/DECISIONS.md#d-032--tái-cấu-trúc-thành-gói-srcmerit_cxr-2026-12-05)). Mô tả một dòng lấy từ docstring của file. File có trang chi tiết thì có link; cột cuối là đường dẫn cũ, nay chỉ còn là shim.

← [`src/merit_cxr/`](../_index.md)

## File

| File | Mô tả | Trang chi tiết | Thay cho (shim) |
|---|---|---|---|
| `__init__.py` | Three-class classification, NLG, CheXbert clinical efficacy, bootstrap, and reporting tables. | — | — |
| `baselines.py` | Trivial three-class baselines, scored with the same paper protocol. | [doc](baselines.py.doc.md) | `training/evaluation/baselines.py` |
| `bootstrap.py` | Bootstrap confidence intervals, resampled by study. | [doc](bootstrap.py.doc.md) | `training/evaluation/bootstrap.py` |
| `chexbert.py` | Optional clinical-metric adapters. | [doc](chexbert.py.doc.md) | `training/evaluation/clinical.py` |
| `chexbert_runner.py` | Clinical Efficacy (CE) of Stage-2 generations with CheXbert (``f1chexbert``). | [doc](chexbert_runner.py.doc.md) | `scripts/score_ce_chexbert.py` |
| `classification.py` | Stage-1 classification metrics, exactly as the META-CXR paper reports them. | [doc](classification.py.doc.md) | `training/evaluation/classification_metrics.py` |
| `config.py` | Validation for the ``evaluation:`` config block. | [doc](config.py.doc.md) | `training/evaluation/config.py` |
| `counterfactual.py` | Counterfactual audit: does the report actually depend on the image? | [doc](counterfactual.py.doc.md) | `training/evaluation/counterfactual.py` |
| `error_analysis.py` | Per-sample error analysis for generated reports. | [doc](error_analysis.py.doc.md) | `training/evaluation/error_analysis.py` |
| `explanation.py` | NumPy-only metrics for evaluating normalized Grad-CAM explanations. | [doc](explanation.py.doc.md) | `training/evaluation/explanation_metrics.py` |
| `nlg.py` | Stage-2 report generation metrics. | [doc](nlg.py.doc.md) | `training/evaluation/generation_metrics.py` |
| `paper_protocol.py` | The two places where the META-CXR paper itself reduces to binary. | [doc](paper_protocol.py.doc.md) | `training/evaluation/paper_protocol.py` |
| `perturbations.py` | Image perturbations for counterfactual auditing. | [doc](perturbations.py.doc.md) | `training/evaluation/perturbations.py` |
| `r1_tables.py` | Paper-protocol Stage-1 table for OFF + residual lateral R1 vs OFF (2026-11-27). | [doc](r1_tables.py.doc.md) | `scripts/r1_stage1_table.py` |
| `stage1_runner.py` | Evaluate Stage-1 classification the way the META-CXR paper does. | [doc](stage1_runner.py.doc.md) | `scripts/evaluate_stage1.py` |
| `stage2_runner.py` | Evaluate generated radiology reports from a JSONL prediction file. | [doc](stage2_runner.py.doc.md) | `scripts/evaluate_stage2.py` |
| `subgroup_analysis.py` | Subgroup evaluation. | [doc](subgroup_analysis.py.doc.md) | `training/evaluation/subgroup_analysis.py` |
| `tables.py` | Assemble evaluation artifacts: JSON, CSV and a Markdown report. | [doc](tables.py.doc.md) | `training/evaluation/report_writer.py` |
| `view_keys.py` | Frontal / lateral key map per study, for joining a lateral-image pass to frontal predictions. | [doc](view_keys.py.doc.md) | `training/evaluation/view_keys.py` |
| `visualization.py` | Plots for Stage-1 evaluation. | [doc](visualization.py.doc.md) | `training/evaluation/visualization.py` |
