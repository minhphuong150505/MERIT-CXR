# `third_party/lavis/data/`
> Cây gói `merit_cxr` từ 0.2.0 (refactor 2026-12-05, quyết định [D-032](../../../_meta/DECISIONS.md#d-032--tái-cấu-trúc-thành-gói-srcmerit_cxr-2026-12-05)). Mô tả một dòng lấy từ docstring của file. File có trang chi tiết thì có link; cột cuối là đường dẫn cũ, nay chỉ còn là shim.

← [`third_party/lavis/`](../_index.md)

## File

| File | Mô tả | Trang chi tiết | Thay cho (shim) |
|---|---|---|---|
| `ReportDataset.py` |  | [doc](ReportDataset.py.doc.md) | — |
| `__init__.py` |  | — | — |
| `chexpert_labels.py` | CheXpert label mapping for Stage-1 classification, kept free of the training stack. | [doc](chexpert_labels.py.doc.md) | — |
| `external_eval.py` | External evaluation sets served through ``MIMIC_CXR_Dataset`` (paper Table 4). | [doc](external_eval.py.doc.md) | — |
| `mimic_cxr_utils.py` | Dependency-light helpers for MIMIC-CXR study sampling. | — | — |
