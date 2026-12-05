# `src/merit_cxr/training/stage1/`
> Cây gói `merit_cxr` từ 0.2.0 (refactor 2026-12-05, quyết định [D-032](../../../../_meta/DECISIONS.md#d-032--tái-cấu-trúc-thành-gói-srcmerit_cxr-2026-12-05)). Mô tả một dòng lấy từ docstring của file. File có trang chi tiết thì có link; cột cuối là đường dẫn cũ, nay chỉ còn là shim.

← [`src/merit_cxr/training/`](../_index.md)

## File

| File | Mô tả | Trang chi tiết | Thay cho (shim) |
|---|---|---|---|
| `__init__.py` | Stage-1 three-phase training (1a/1b/1c), retired-key guards, and ITC gate. | — | — |
| `itc_gate.py` | The ITC retrieval gate, shared by scripts/check_itc_gate.py and the runner. | [doc](itc_gate.py.doc.md) | `pretraining/itc_gate.py` |
| `phases.py` | Three-phase representation learning, as the META-CXR paper describes it. | [doc](phases.py.doc.md) | `pretraining/phases.py` |
| `retired_keys.py` | Config keys that turned the paper's three-class task into a binary one. | [doc](retired_keys.py.doc.md) | `pretraining/retired_keys.py` |
| `trainer.py` | Stage-1 three-phase training orchestrator (Phases 1a, 1b, 1c). | [doc](trainer.py.doc.md) | `pretraining/train.py` |
