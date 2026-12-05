# `src/merit_cxr/`
> Cây gói `merit_cxr` từ 0.2.0 (refactor 2026-12-05, quyết định [D-032](../../_meta/DECISIONS.md#d-032--tái-cấu-trúc-thành-gói-srcmerit_cxr-2026-12-05)). Mô tả một dòng lấy từ docstring của file. File có trang chi tiết thì có link; cột cuối là đường dẫn cũ, nay chỉ còn là shim.

## Thư mục con

- [`cli/`](cli/_index.md)
- [`cues/`](cues/_index.md)
- [`data/`](data/_index.md)
- [`evaluation/`](evaluation/_index.md)
- [`explainability/`](explainability/_index.md)
- [`inference/`](inference/_index.md)
- [`models/`](models/_index.md)
- [`prompts/`](prompts/_index.md)
- [`runtime/`](runtime/_index.md)
- [`safety/`](safety/_index.md)
- [`training/`](training/_index.md)

## File

| File | Mô tả | Trang chi tiết | Thay cho (shim) |
|---|---|---|---|
| `__init__.py` | MERIT-CXR: Multi-view Expert-token Reporting with Indication and Temporal context. | — | — |
| `__main__.py` | Package module entry point for ``python -m merit_cxr``. | — | — |
| `schemas.py` | Core domain schemas shared across MERIT-CXR stages. | [doc](schemas.py.doc.md) | `training/evaluation/schemas.py`, `training/run_context.py` |
