# `src/merit_cxr/explainability/`
> Cây gói `merit_cxr` từ 0.2.0 (refactor 2026-12-05, quyết định [D-032](../../../_meta/DECISIONS.md#d-032--tái-cấu-trúc-thành-gói-srcmerit_cxr-2026-12-05)). Mô tả một dòng lấy từ docstring của file. File có trang chi tiết thì có link; cột cuối là đường dẫn cũ, nay chỉ còn là shim.

← [`src/merit_cxr/`](../_index.md)

## File

| File | Mô tả | Trang chi tiết | Thay cho (shim) |
|---|---|---|---|
| `__init__.py` | Post-hoc explainability for the Stage-2 language head. | — | — |
| `attention_capture.py` | The only module here that touches a live model. | [doc](attention_capture.py.doc.md) | `training/explainability/attention_capture.py` |
| `projection.py` | Feature-grid coordinates to image coordinates. Pure tensor. | [doc](projection.py.doc.md) | `training/explainability/projection.py` |
| `rollout.py` | Gradient-weighted attention rollout, as pure tensor algebra. | [doc](rollout.py.doc.md) | `training/explainability/rollout.py` |
| `sentence_attribution.py` | Split a generated report into sentences and attach labels, NLL and coverage. | [doc](sentence_attribution.py.doc.md) | `training/explainability/sentence_attribution.py` |
