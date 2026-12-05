# `src/merit_cxr/data/`
> Cây gói `merit_cxr` từ 0.2.0 (refactor 2026-12-05, quyết định [D-032](../../../_meta/DECISIONS.md#d-032--tái-cấu-trúc-thành-gói-srcmerit_cxr-2026-12-05)). Mô tả một dòng lấy từ docstring của file. File có trang chi tiết thì có link; cột cuối là đường dẫn cũ, nay chỉ còn là shim.

← [`src/merit_cxr/`](../_index.md)

## Thư mục con

- [`preprocessing/`](preprocessing/_index.md)

## File

| File | Mô tả | Trang chi tiết | Thay cho (shim) |
|---|---|---|---|
| `__init__.py` | Dataset preprocessing, CheXpert labels, manifests, clinical/temporal context, and transforms. | — | — |
| `collate.py` | Collation helpers for Stage-2 record batches. | — | — |
| `context.py` | Clinical context for a study: its INDICATION/HISTORY and the previous FINDINGS. | [doc](context.py.doc.md) | `training/dataio/study_context.py` |
| `dataset.py` | Dataset abstractions for Stage-1 and Stage-2 training/inference. | — | — |
| `labels.py` | CheXpert label mapping for Stage-1 classification, kept free of the training stack. | — | — |
| `manifest.py` | Split-manifest loading for the native MedGemma pipeline. | [doc](manifest.py.doc.md) | `training/dataio/manifest.py` |
| `transforms.py` | Vision preprocessing transforms for Stage-1 encoders and lateral Swin. | — | `vision_encoders/pubmedclip/preprocess.py` |
| `validate_manifest.py` | Standalone fail-fast validation of the preprocessed split manifests. | [doc](validate_manifest.py.doc.md) | `training/dataio/validate_manifest.py` |
