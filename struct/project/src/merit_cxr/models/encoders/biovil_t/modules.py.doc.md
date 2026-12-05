> **Vị trí từ 0.2.0 (2026-12-05):** `src/merit_cxr/models/encoders/biovil_t/modules.py`. Trang này trước đây mô tả `biovil_t/modules.py`, nay chỉ còn là shim trỏ về module trên. Nội dung bên dưới viết trước refactor; tên hàm và hành vi không đổi (đã so AST), chỉ đường dẫn import đổi.

> Source: `biovil_t/modules.py` (85 dòng)
> Status: 🟡 CONDITIONAL — downstream heads
> Last verified against source: 2026-08-12

# `biovil_t/modules.py`

## Purpose

Các head nhỏ dùng trên embedding BioViL.

| Class | Vai trò |
|---|---|
| `MLP` | Projection/classification MLP có activation/dropout tùy cấu hình |
| `MultiTaskModel` | Nhiều classifier task trên cùng representation |

`ImageModel.create_downstream_classifier()` có thể dựng `MultiTaskModel`, nhưng
đường Meta-CXR Stage 1 lấy patch embedding và dùng MHCAC, không dùng head này.

## Status

Code khả dụng qua API BioViL, nhưng conditional đối với Meta-CXR hiện tại; không
gắn nhãn unused vì external/downstream caller có thể dùng.

← [`biovil_t/`](../../../../../biovil_t/_index.md) · [HOME](../../../../../../HOME.md)
