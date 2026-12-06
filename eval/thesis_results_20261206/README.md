# Thesis Evaluation Bundle (2026-12-06)

Structured scripts and publication-ready outputs for **MERIT-CXR** (*Multi-view Expert-token Reporting with Indication and Temporal context*) on **MIMIC-CXR-JPG**.

## Directory Layout

- `scripts/` — Reproducible Python scripts (CLI-driven, zero hardcoded personal paths)
  - `generate_algorithm1.py` — Algorithm 1: Inference Process of MERIT-CXR (LaTeX, Markdown, PNG, PDF)
  - `generate_table1_dataset.py` — Table 1a (multi-view Frontal/Lateral/PL split breakdown) & Table 1b (3-class CheXpert label counts: study-level original, study-level blank-as-negative, image-level all-views) + chart
  - `generate_table2_3_stage2.py` — Table 2 (Standard NLP: BLEU-1..4, METEOR, ROUGE-L, CIDEr) & Table 3 (Clinical Efficacy: BERTScore, CheXbert Macro/Micro P/R/F1-14 & F1-5) across presets `(A)`, `(A+R1)`, `(B)`, `(C)` + comparison chart
  - `generate_stage1_roc_and_table_a1.py` — Figure 5 (3-class one-vs-rest AUC-ROC curves for all 14 pathologies, `OFF` and `OFF+R1`) & Table A1 (Appendix per-observation test `n = 3,269`, argmax + paired bootstrap `Δ AP-P on PL [95% CI]`) + forest plot
  - `generate_figure6_qualitative.py` — Figure 6 (5-column qualitative comparison on paired frontal+lateral `PL` test studies with 6-layer MHCAC stacked attention map)
- `results/` — Generated tables (`.md`, `.csv`, `.tex`, `.json`), Vietnamese thesis summary (`tong_hop_ket_qua_vi.md`), and figures (`.png`, `.pdf`)

## Privacy & Git Hygiene

- All `.png` / `.jpg` / `.npz` / `.jsonl` files are globally ignored by `.gitignore`.
- Aggregate tables (`table1_*`, `table2_*`, `table3_*`, `table_a1_*`, `algorithm1_*`) contain zero `subject_id` / `study_id` / `dicom_id`, zero image paths, and zero raw report text.
- `results/figure6_qualitative_comparison.png` contains MIMIC-CXR radiographs and report excerpts and is strictly **local-only** (git-ignored; never commit or redistribute publicly under the PhysioNet DUA).
