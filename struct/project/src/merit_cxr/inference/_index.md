# `src/merit_cxr/inference/`
> Cây gói `merit_cxr` từ 0.2.0 (refactor 2026-12-05, quyết định [D-032](../../../_meta/DECISIONS.md#d-032--tái-cấu-trúc-thành-gói-srcmerit_cxr-2026-12-05)). Mô tả một dòng lấy từ docstring của file. File có trang chi tiết thì có link; cột cuối là đường dẫn cũ, nay chỉ còn là shim.

← [`src/merit_cxr/`](../_index.md)

## File

| File | Mô tả | Trang chi tiết | Thay cho (shim) |
|---|---|---|---|
| `__init__.py` | Inference pipelines: Stage-1 feature extraction, classification, and Stage-2 generation. | — | — |
| `classify.py` | Stage-1 classification inference and prediction-level R1 combination. | — | — |
| `extract_features.py` | Stage-1 feature extraction: frozen-encoder cache precompute and Stage-2 record builder. | — | — |
| `generate.py` | Generate FINDINGS with MedGemma and write the JSONL evaluate_stage2.py reads. | [doc](generate.py.doc.md) | `scripts/generate_stage2_reports.py` |
| `precompute_features.py` | Precompute frozen vision-encoder features for the MIMIC-CXR pretraining set. | [doc](precompute_features.py.doc.md) | `pretraining/precompute_features.py` |
