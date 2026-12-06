# Table A1 (Appendix): Per-Observation Classification on MIMIC-CXR Test Split (n = 3,269; argmax)

| Observation | Test P / U (n) | AUROC-P OFF | AUROC-P OFF+R1 | Weighted F1 OFF | Weighted F1 OFF+R1 | Δ AP-P on PL [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| **Atelectasis** | 731 / 191 | 0.7658 | 0.7657 | 0.6359 | 0.6592 | +0.0243 [+0.0045, +0.0396] |
| **Cardiomegaly** | 866 / 115 | 0.7574 | 0.7649 | 0.4077 | 0.5409 | +0.0402 [+0.0143, +0.0657] |
| **Consolidation** | 220 / 97 | 0.7642 | 0.7365 | 0.8228 | 0.8306 | +0.0049 [-0.0130, +0.0268] |
| **Edema** | 683 / 289 | 0.8446 | 0.8443 | 0.6824 | 0.6890 | +0.0174 [-0.0005, +0.0351] |
| **Pleural Effusion** | 1,074 / 130 | 0.8888 | 0.8903 | 0.7302 | 0.7418 | +0.0241 [+0.0157, +0.0335] |
| Enlarged Cardiomediastinum | 151 / 204 | 0.6606 | 0.6841 | 0.8414 | 0.8417 | +0.0034 [-0.0051, +0.0207] |
| Fracture | 89 / 4 | 0.6854 | 0.6179 | 0.9573 | 0.9573 | +0.0037 [-0.0163, +0.0336] |
| Lung Lesion | 123 / 18 | 0.7393 | 0.7217 | 0.9310 | 0.9339 | -0.0125 [-0.0351, +0.0038] |
| Lung Opacity | 1,038 / 79 | 0.7234 | 0.7248 | 0.6287 | 0.6520 | +0.0267 [+0.0120, +0.0409] |
| No Finding | 568 / 0 | 0.8201 | 0.8203 | 0.8226 | 0.8345 | +0.0000 [+0.0000, +0.0000] |
| Pleural Other | 63 / 16 | 0.8485 | 0.8180 | 0.9624 | 0.9638 | -0.0013 [-0.0190, +0.0117] |
| Pneumonia | 335 / 350 | 0.7353 | 0.7036 | 0.6973 | 0.7068 | +0.0172 [-0.0010, +0.0405] |
| Pneumothorax | 112 / 19 | 0.8676 | 0.8765 | 0.9299 | 0.9390 | -0.0079 [-0.1220, +0.0724] |
| Support Devices | 1,125 / 4 | 0.9038 | 0.9055 | 0.7842 | 0.8090 | +0.0031 [-0.0143, +0.0208] |
| **Mean (5 main findings)** | — | **0.8042** | **0.8003** | **0.6558** | **0.6923** | **+0.0222** |
| **Mean (all 14 findings)** | — | **0.7861** | **0.7767** | **0.7738** | **0.7928** | **+0.0102** |

> **Note:** Bold observations denote the 5 CheXpert competition findings (`F1-5`). `AUROC-P` on the full pooled test split (`n=3,269`) is raw (uncalibrated across PL vs. non-PL scales); within PL (`n=1,196`), R1 lifts positive AUROC by `+0.0070` and `AP-P(5)` by `+0.0222`. Weighted F1 follows the paper's argmax three-class protocol (`zero_division=1.0`).
