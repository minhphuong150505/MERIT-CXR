> **Vị trí từ 0.2.0 (2026-12-05):** `src/merit_cxr/prompts/templates.py`. Trang này trước đây mô tả `stage2/prompts/templates.py`, nay chỉ còn là shim trỏ về module trên. Nội dung bên dưới viết trước refactor; tên hàm và hành vi không đổi (đã so AST), chỉ đường dẫn import đổi.

> Source: `stage2/prompts/templates.py` (116 dòng)
> Status: ✅ ACTIVE
> Last verified against source: 2026-08-12

# `stage2/prompts/templates.py`

## Purpose
Chuỗi template và **hash của chúng**.

## Why it exists
`template_hash()` (`:114`) khiến một thay đổi template nhỏ nhất cũng đổi hash ghi
vào metadata. Không có nó, hai kết quả sinh bằng hai template khác nhau trông
giống hệt nhau trong file kết quả.

## Status
```text
✅ ACTIVE
```

## Main items
| Hàm | Dòng |
|---|---|
| `sentence_constraint(min_sentences, max_sentences)` | 100 |
| `join_or_none(names)` | 110 |
| `template_hash(visual_mode, length=16)` | 114 |

## Calls / Called by
Gọi: `hashlib`, `schemas.VisualMode`.
Được gọi: `builder.py`; `fig9:151` (`template_hash as _prompt_template_hash`).

## Side effects
Không.

## Related tests
`tests/test_stage2_prompts.py`

## Developer notes
**Đổi template = đổi hash = kết quả cũ không so sánh trực tiếp được với mới.** Đó
là chủ ý. Ghi lại hash trong mọi báo cáo.

## Source relationships

- **Parent:** [`_index.md`](../../../stage2/prompts/_index.md)

← [HOME](../../../../HOME.md)
## Identity correction (2026-09-08)

`TEMPLATE_VERSION=stage2_prompt_v2_cue_states_v1` ghi nhận thay đổi semantics của builder, dù text fragment cũ vẫn giữ. Không dùng metric của `none` cũ để đại diện cho prompt mới.

## `FINDING_TOKEN_HEADER` — đã gỡ 2026-11-27 cùng nhánh finding token (D-029)

`template_hash(visual_mode, length)` không còn tham số `finding_token_count`. Khi nhánh tắt nó chưa từng thêm gì vào payload, nên hash của mọi mode giữ nguyên từng byte.

