# Table 1a: MERIT-CXR Multi-View MIMIC-CXR-JPG Split & View Distribution

| Split | Total Images | Frontal (PA+AP) | Lateral (LAT+LL) | Other Views | Total Studies | CheXpert Labelled | Paired PL (Frontal+Lat) | Frontal-Only | Stage-2 Valid `FINDINGS` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 368,960 | 237,972 | 115,647 | 15,341 | 222,758 | 220,379 | 103,239 (46.3%) | 110,126 | 170,370 |
| Val | 2,991 | 1,959 | 908 | 124 | 1,808 | 1,786 | 800 (44.2%) | 933 | 1,360 |
| Test | 5,159 | 3,403 | 1,431 | 325 | 3,269 | 3,248 | 1,199 (36.7%) | 1,842 | 2,800 |
| **Total** | **377,110** | **243,334** | **117,986** | **15,790** | **227,835** | **225,413** | **105,238 (46.2%)** | **112,901** | **174,530** |

> **Note on PL indexing:** Raw study presence counts (`PA/AP` + `LATERAL/LL`) give `103,239 / 800 / 1,199` studies (train/val/test). Under `build_study_index` (`anchor_priority=[PA, AP, lateral]`, `max_aux_views=1`), paired PL counts are `103,062 / 797 / 1,196`.
