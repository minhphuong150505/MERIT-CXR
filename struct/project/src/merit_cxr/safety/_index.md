# `src/merit_cxr/safety/`
> Cây gói `merit_cxr` từ 0.2.0 (refactor 2026-12-05, quyết định [D-032](../../../_meta/DECISIONS.md#d-032--tái-cấu-trúc-thành-gói-srcmerit_cxr-2026-12-05)). Mô tả một dòng lấy từ docstring của file. File có trang chi tiết thì có link; cột cuối là đường dẫn cũ, nay chỉ còn là shim.

← [`src/merit_cxr/`](../_index.md)

## File

| File | Mô tả | Trang chi tiết | Thay cho (shim) |
|---|---|---|---|
| `__init__.py` | Claim parsing, verification, and report reconciliation (stdlib-only). | — | — |
| `claims.py` | Claim schema and the baseline parser that turns a draft report into claims. | [doc](claims.py.doc.md) | `safety/claims.py` |
| `pipeline.py` | Orchestration: draft report -> verified claims -> final report or abstention. | [doc](pipeline.py.doc.md) | `safety/pipeline.py` |
| `reconciler.py` | Rule-based reconciliation of a draft report against independent evidence. | [doc](reconciler.py.doc.md) | `safety/reconciler.py` |
| `verifiers.py` | Independent checks on a draft report's claims. | [doc](verifiers.py.doc.md) | `safety/verifiers.py` |
