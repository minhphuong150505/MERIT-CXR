# `src/merit_cxr/models/reporting/`
> Cây gói `merit_cxr` từ 0.2.0 (refactor 2026-12-05, quyết định [D-032](../../../../_meta/DECISIONS.md#d-032--tái-cấu-trúc-thành-gói-srcmerit_cxr-2026-12-05)). Mô tả một dòng lấy từ docstring của file. File có trang chi tiết thì có link; cột cuối là đường dẫn cũ, nay chỉ còn là shim.

← [`src/merit_cxr/models/`](../_index.md)

## File

| File | Mô tả | Trang chi tiết | Thay cho (shim) |
|---|---|---|---|
| `__init__.py` | Stage-2 MedGemma reporting model, visual token projector, and capability checks. | — | — |
| `capabilities.py` | Multimodal capability validation for the native MedGemma pipeline. | [doc](capabilities.py.doc.md) | `training/medgemma/capabilities.py` |
| `medgemma.py` | MedGemma 1.5 4B (4-bit NF4 + QLoRA) reporting model wrapper. | — | — |
| `projector.py` | Soft-token injection: substituting projected image features into the LM. | [doc](projector.py.doc.md) | `training/medgemma/soft_tokens.py` |
