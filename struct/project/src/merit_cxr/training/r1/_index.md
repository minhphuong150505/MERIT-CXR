# `src/merit_cxr/training/r1/`
> Cây gói `merit_cxr` từ 0.2.0 (refactor 2026-12-05, quyết định [D-032](../../../../_meta/DECISIONS.md#d-032--tái-cấu-trúc-thành-gói-srcmerit_cxr-2026-12-05)). Mô tả một dòng lấy từ docstring của file. File có trang chi tiết thì có link; cột cuối là đường dẫn cũ, nay chỉ còn là shim.

← [`src/merit_cxr/training/`](../_index.md)

## File

| File | Mô tả | Trang chi tiết | Thay cho (shim) |
|---|---|---|---|
| `__init__.py` | R1 lateral expert LoRA training and prediction-level residual stacking fit. | — | — |
| `fit_fusion.py` | Output-level residual R1 on a frozen OFF model, for PL studies only; reading rule of Step 0/1/2a. | [doc](fit_fusion.py.doc.md) | `scripts/residual_stack.py` |
| `train_expert.py` | Step 1: adapt MedCLIP-Swin to one view with LoRA; L_frozen / L_lora / C_lora experts on PL studies. | [doc](train_expert.py.doc.md) | `scripts/lateral_lora_fit.py` |
