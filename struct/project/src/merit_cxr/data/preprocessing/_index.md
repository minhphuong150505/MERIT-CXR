# `src/merit_cxr/data/preprocessing/`
> Cây gói `merit_cxr` từ 0.2.0 (refactor 2026-12-05, quyết định [D-032](../../../../_meta/DECISIONS.md#d-032--tái-cấu-trúc-thành-gói-srcmerit_cxr-2026-12-05)). Mô tả một dòng lấy từ docstring của file. File có trang chi tiết thì có link; cột cuối là đường dẫn cũ, nay chỉ còn là shim.

← [`src/merit_cxr/data/`](../_index.md)

## File

| File | Mô tả | Trang chi tiết | Thay cho (shim) |
|---|---|---|---|
| `__init__.py` | MIMIC-CXR split preparation, report section parsing, and explanation masks. | — | — |
| `explanation_masks.py` | Build privacy-sensitive explanation-mask caches for Stage-1 training. | [doc](explanation_masks.py.doc.md) | `preporcessing/build_explanation_masks.py` |
| `mimic_cxr.py` | Preprocess the full MIMIC-CXR (p10-p19) metadata + reports into train/val/test CSVs. | [doc](mimic_cxr.py.doc.md) | `preporcessing/preprocess_mimic_cxr.py` |
| `report_parser.py` | Dependency-free FINDINGS parser for MIMIC-CXR text reports. | [doc](report_parser.py.doc.md) | `preporcessing/mimic_report_parser.py` |
