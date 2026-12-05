# `src/merit_cxr/runtime/`
> Cây gói `merit_cxr` từ 0.2.0 (refactor 2026-12-05, quyết định [D-032](../../../_meta/DECISIONS.md#d-032--tái-cấu-trúc-thành-gói-srcmerit_cxr-2026-12-05)). Mô tả một dòng lấy từ docstring của file. File có trang chi tiết thì có link; cột cuối là đường dẫn cũ, nay chỉ còn là shim.

← [`src/merit_cxr/`](../_index.md)

## File

| File | Mô tả | Trang chi tiết | Thay cho (shim) |
|---|---|---|---|
| `__init__.py` | Runtime infrastructure: configuration, checkpoints, artifacts, cache, device, logging. | — | — |
| `artifacts.py` | Standardized external runtime workspace and experiment manifest management. | — | — |
| `budget.py` | Wall-clock GPU budget controller for long training/inference runs. | [doc](budget.py.doc.md) | `runtime/budget.py` |
| `cache.py` | Feature cache and Stage-1 record cache identity & compatibility checks. | — | — |
| `checkpoints.py` | Checkpoint I/O, atomic saves, RNG snapshots, and resumable training state. | [doc](checkpoints.py.doc.md) | `training/torch_io.py`, `training/trainer/checkpointing.py`, `training/trainer/state.py` |
| `config.py` | Lazy configuration and environment-path management for MERIT-CXR. | — | — |
| `device.py` | Device and dtype selection for inference and training runs. | [doc](device.py.doc.md) | `runtime/device.py` |
| `lavis_bridge.py` | Isolated bridge to vendored ``third_party/lavis``. | — | — |
| `logging.py` | Structured logging configuration for MERIT-CXR CLIs and pipelines. | — | — |
