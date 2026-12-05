# Evaluation Guide

All evaluation runs strictly offline on saved prediction artifacts (`.npz` for Stage 1, `.jsonl` for Stage 2). Never tune thresholds, cutpoints, or hyperparameters on the test set.

## Stage 1 — Three-Class Classification (Paper Protocol: Argmax)

```bash
python -m merit_cxr evaluate classification -- \
  --predictions /path/to/test_predictions_epoch_best.npz \
  --output-dir /path/to/runtime/metrics/stage1_test
```

Reported metrics:
- **Weighted Precision / Recall / F1** (`zero_division=1`, averaged over all 14 CheXpert findings)
- **Mean Weighted F1-5** (`Atelectasis`, `Cardiomegaly`, `Consolidation`, `Edema`, `Pleural Effusion`)
- **Macro Recall** (3-class balanced accuracy averaged over 14 findings — used for Stage-1 checkpoint selection)
- **One-vs-Rest AUROC** per class (`Negative`, `Positive`, `Uncertain`) across all 14 findings
- **95% Bootstrap CIs** (`1,000` study resamples, seed `42`)

### Paired `OFF + R1` vs `OFF` Table

```bash
python -m merit_cxr evaluate r1-table -- \
  --arms /path/to/saved_arms.npz \
  --out /path/to/runtime/metrics/r1_stage1_table.json
```

## Stage 2 — Report Generation (NLG + CheXbert Clinical Efficacy)

```bash
# NLG metrics (BLEU-1..4, METEOR, ROUGE-L, CIDEr, BERTScore) + 95% bootstrap CIs
python -m merit_cxr evaluate reporting -- \
  --predictions /path/to/generated_test.jsonl \
  --metrics bleu,rouge,meteor,cider,bertscore \
  --skip-clinical-metrics \
  --bootstrap-samples 1000 \
  --split test \
  --output-dir /path/to/runtime/metrics/stage2_nlg

# Clinical efficacy via CheXbert (run in isolated `.venv-chexbert`)
python -m merit_cxr evaluate chexbert -- \
  --predictions /path/to/generated_test.jsonl \
  --output /path/to/runtime/metrics/stage2_chexbert.json
```

When comparing two Stage-2 runs on the same `n = 2,800` test cohort, always evaluate **paired study-level bootstrap deltas** against the measured Stage-2 seed-noise band (`BERTScore NB = 0.0054`, `CheXbert micro F1-14 NB = 0.0192`).
