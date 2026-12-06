# Table 2: Standard NLP Metrics on MIMIC-CXR Test Set

| Method | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr |
|---|---:|---:|---:|---:|---:|---:|---:|
| METransformer [37] | 0.379 | 0.245 | 0.171 | 0.124 | 0.152 | 0.291 | 0.362 |
| KiUT [45] | 0.362 | 0.233 | 0.162 | 0.113 | 0.160 | 0.285 | — |
| R2GenGPT [72] | 0.401 | 0.264 | 0.185 | 0.134 | 0.160 | 0.297 | 0.269 |
| Med-PaLM 12B [73] | 0.351 | 0.238 | 0.162 | 0.104 | — | 0.262 | 0.234 |
| Flamingo-CXR [35] | 0.347 | 0.230 | 0.158 | 0.101 | — | 0.297 | 0.138 |
| RaDialog-RG [17] | 0.360 | 0.240 | 0.168 | 0.095 | 0.140 | 0.271 | — |
| KARGEN [39] | 0.417 | 0.278 | 0.192 | 0.140 | 0.165 | 0.305 | 0.289 |
| MAIRA-2 [33] | 0.460 | — | — | 0.231 | — | 0.384 | — |
| META-CXR (Paper) | 0.390 | 0.255 | 0.175 | 0.102 | 0.173 | 0.280 | 0.291 |
| MERIT-CXR (A: Paper Inputs) | 0.363 | 0.218 | 0.143 | 0.100 | 0.143 | 0.268 | 0.160 |
| MERIT-CXR (A+R1: Paper Inputs + R1) | 0.371 | 0.224 | 0.147 | 0.104 | 0.145 | 0.269 | 0.146 |
| MERIT-CXR (B: OFF + Context)* | 0.441 | 0.315 | 0.243 | 0.195 | 0.193 | 0.357 | 0.431 |
| **MERIT-CXR (C: Full OFF + R1 + Context)*** | 0.442 | 0.316 | 0.243 | 0.196 | 0.194 | 0.358 | 0.437 |

> **\*Non-equivalent input warning:** Runs (B) and (C) condition Stage 2 on clinical indication and strictly earlier prior `FINDINGS` (`paper_context`), whereas META-CXR and literature baselines (except MAIRA-2 which also uses prior/indication) do not. Under identical image-only inputs (A, A+R1), our MedGemma 4B run scores below META-CXR's Vicuna-7B numbers.
