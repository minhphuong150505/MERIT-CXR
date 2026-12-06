# Table 3: Clinical and Domain-Specific Metrics on MIMIC-CXR Test Set

| Method | BERTScore | RadGraph F1 | RadCliQ (↓) | Macro P (14) | Macro R (14) | Macro F1 (14) | Micro F1 (14) | Macro F1 (5) | Micro F1 (5) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| METransformer [37] | — | — | — | 0.364 | 0.309 | 0.311 | — | — | — |
| KiUT [45] | — | — | — | 0.371 | 0.318 | 0.321 | — | — | — |
| R2GenGPT [72] | 0.415 | 0.187 | 1.207 | 0.392 | 0.387 | 0.389 | — | — | — |
| Med-PaLM 12B [73] | — | 0.252 | — | — | — | 0.373 | — | — | — |
| Flamingo-CXR [35] | — | 0.205 | — | — | — | — | — | — | — |
| RaDialog-RG [17] | 0.400 | — | — | — | — | 0.394 | — | — | — |
| KARGEN [39] | 0.421 | 0.203 | 1.165 | — | — | — | — | — | — |
| MAIRA-2 [33] | — | 0.346 | 2.640 | — | — | 0.416 | — | — | — |
| META-CXR (Paper) | 0.426 | 0.224 | 1.211 | 0.411 | 0.465 | 0.428 | — | — | — |
| MERIT-CXR (A: Paper Inputs) | 0.371 | — | — | 0.379 | 0.312 | 0.318 | 0.493 | 0.475 | 0.543 |
| MERIT-CXR (A+R1: Paper Inputs + R1) | 0.375 | — | — | 0.381 | 0.316 | 0.324 | 0.499 | 0.480 | 0.548 |
| MERIT-CXR (B: OFF + Context)* | 0.469 | — | — | 0.532 | 0.394 | 0.427 | 0.556 | 0.536 | 0.599 |
| **MERIT-CXR (C: Full OFF + R1 + Context)*** | 0.471 | — | — | 0.519 | 0.400 | 0.427 | 0.565 | 0.536 | 0.607 |

> **Notes:**
> 1. BERTScore uses `distilroberta-base` with baseline rescaling.
> 2. META-CXR uses the CheXpert rule-based labeler while MERIT-CXR uses CheXbert (`f1chexbert`, positive/uncertain = 1), so Macro F1-14 is an approximate comparison.
> 3. Paired bootstrap ablation on `n = 2,800` (Seed Noise Band: BERTScore `0.0054`, CheXbert Micro F1-14 `0.0192`): `B − A` (Stage-2 change bundle) yields BERTScore `+0.0978 [+0.0923, +0.1039]` and CheXbert Micro F1-14 `+0.0631 [+0.0522, +0.0744]` (clearly above seed noise); `C − B` and `A+R1 − A` lie within the single-seed noise band.
