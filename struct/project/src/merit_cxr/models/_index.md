# `src/merit_cxr/models/`
> Cây gói `merit_cxr` từ 0.2.0 (refactor 2026-12-05, quyết định [D-032](../../../_meta/DECISIONS.md#d-032--tái-cấu-trúc-thành-gói-srcmerit_cxr-2026-12-05)). Mô tả một dòng lấy từ docstring của file. File có trang chi tiết thì có link; cột cuối là đường dẫn cũ, nay chỉ còn là shim.

← [`src/merit_cxr/`](../_index.md)

## Thư mục con

- [`encoders/`](encoders/_index.md)
- [`fusion/`](fusion/_index.md)
- [`mhcac/`](mhcac/_index.md)
- [`reporting/`](reporting/_index.md)

## File

| File | Mô tả | Trang chi tiết | Thay cho (shim) |
|---|---|---|---|
| `__init__.py` | Neural network architectures for Stage 1, R1 lateral expert, and Stage 2 reporting. | — | — |
| `lateral.py` | R1 Lateral Expert model architecture: MedCLIP Swin-Tiny + LoRA + attention head. | — | — |
| `meta_former.py` | META-Former / Q-Former lazy facade over vendored ``third_party/lavis``. | — | — |
| `stage1.py` | Every LAVIS/Stage-1 import in the Stage-2 pipeline, isolated to one module. | [doc](stage1.py.doc.md) | `training/stage1/lavis_loader.py` |
