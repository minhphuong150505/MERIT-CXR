> **Vị trí từ 0.2.0 (2026-12-05):** `src/merit_cxr/schemas.py`. Trang này trước đây mô tả `training/evaluation/schemas.py`, nay chỉ còn là shim trỏ về module trên. Nội dung bên dưới viết trước refactor; tên hàm và hành vi không đổi (đã so AST), chỉ đường dẫn import đổi.

> Source: `training/evaluation/schemas.py` (359 dòng)
> Status: ✅ ACTIVE
> Last verified against source: 2026-08-20

# `schemas.py`

> ⚠⚠ **D-023 (2026-09-29) — ba lớp, không bao giờ nhị phân.** Đã XÓA `META_LABELS`, `mention_probabilities`, `positive_probabilities`, `macro_pathology_indices`. Xem [D-023](../../_meta/DECISIONS.md#d-023--ba-lớp-không-bao-giờ-nhị-phân-gỡ-toàn-bộ-khung-nhị-phân).


## Purpose

Schema có kiểu cho dữ liệu evaluation: `ClassificationPredictions` (đọc `.npz`) và
`GenerationRecord` (đọc `.jsonl`). Cộng `_digest` để tạo `sample_key` **có salt**.

## Why it exists

Evaluator đọc file do inference sinh ra. Nếu không có schema, một `.npz` sai cấu
trúc sẽ tạo ra metric sai mà không ai biết. `SchemaError` fail sớm và rõ.

## Status

```text
✅ ACTIVE
```

## Main items

| Tên | Dòng | Vai trò |
|---|---|---|
| `ClassificationPredictions` | 64 | ★ logits, labels, keys, split |
| `GenerationRecord` | 246 | ★ prediction + reference |
| `load_generation_records(path)` | 270 | Đọc `.jsonl` |
| `save_generation_records(...)` | 326 | Ghi `.jsonl` |
| `build_sample_keys(...)` | 228 | ★ Khóa mẫu **có salt** |
| `_digest(value, salt)` | 58 | Băm |
| `SchemaError` | 54 | |
| `CLASS_NAMES` | — | `negative`/`positive`/`uncertain` |

## Mã hóa nhãn

`0 = negative, 1 = positive, 2 = uncertain` — docstring `:19` ghi nó **khớp
`ReportDataset`**. Hai nơi phải đồng bộ.

`MISSING`, `POSITIVE`, `UNCERTAIN` được `uncertain_policy.py:33` import lại.

## ⚠ `sample_key` có salt

Không phải `study_id`. Nhờ vậy file kết quả **không mang định danh bệnh nhân** mà
vẫn ghép được các bản ghi với nhau.

## `mention_probabilities` (thêm 2026-08-20)

Field optional `[N, P]`: xác suất của **mention gate** — *"báo cáo có nhắc tới
finding này không?"*. Chỉ có ở run mà eval hook thu thập gate
(`model/lavis/tasks/image_text_pretrain.py`).

Đây là thừa số mà `label_framing.presence_scores` (đã XÓA, D-023) nhân
vào `q_positive` để ra `P(present)`. Không có nó thì score `marginal_presence`
**raise**, không rơi ngầm về `conditional_positive`.

Được validate shape trong `__post_init__`, ghi/đọc qua `save()`/`load()`. File
`.npz` cũ không có key này → `load()` trả `None`, không lỗi.

## Calls / Called by

Gọi: `numpy`, `hashlib`, `json`.
Được gọi: `scripts/evaluate_stage1.py:46`, `evaluate_stage2.py:53`,
`calibrate_thresholds.py:30`; `tasks/image_text_pretrain.py:259`;
`classification_metrics.py:33`, `threshold_calibration.py:40`, `baselines.py:29`,
`uncertain_policy.py:33`; nhiều test.

## Side effects

Đọc/ghi file.

## Error / edge cases

`SchemaError` khi shape/khóa sai.

## Related tests

`tests/test_classification_metrics.py:29` · `tests/test_evaluation_integration.py:28` ·
`tests/test_generation_metrics.py:39`

## Developer notes

⚠ `.npz` và `.jsonl` là **dẫn xuất từ dữ liệu bệnh nhân**. `.gitignore` chặn cả hai.
Đừng commit, đừng đưa vào `struct/`.

## Source relationships

- **Parent:** [`training/evaluation/`](../../training/evaluation/_index.md)
- **Related:** [`schemas.py`](schemas.py.doc.md) · [`scripts/_index.md`](../../scripts/_index.md)

← [HOME](../../../HOME.md)


---

## Gộp từ trang cũ của `training/run_context.py`

> Source: `training/run_context.py` (81 dòng)
> Status: ✅ ACTIVE
> Last verified against source: 2026-10-10

# `training/run_context.py`

## Purpose

`Stage1Context` — gói mọi thứ cần để định vị và tái tạo một Stage-1 run: tên run,
đường config override, đường checkpoint override, threshold Eq. 22 và (từ 2026-10-10)
`cutpoints` — `{bệnh: (t1, t2)}` cho `--cue-rule cutpoints`, đóng băng như threshold.

## Why it exists

Trước đây các giá trị này là **global mutable** trong `fig9`. Code hiện tại đã
hoàn tất migration: `run_medgemma_qlora.main()` tạo một context tại `:418-423`
và truyền tường minh vào các hàm build/evaluate. `fingerprint_payload()` đưa đúng
identity đó vào fingerprint artifact.

## Status

```text
✅ ACTIVE
```

## Main class

`Stage1Context` (`:26`) — dataclass

| Method | Dòng | Vai trò |
|---|---|---|
| `__post_init__` | 38 | Validate + đóng băng mapping threshold |
| `resolve_config_path(default)` | 57 | Đường config, có override |
| `resolve_checkpoint_path(root)` | 61 | `<root>/<run>/checkpoint_best.pth` |
| `threshold_for(abnormality)` | 67 | Threshold một bệnh lý |
| `fingerprint_payload()` | 70 | ★ Vân tay ghi vào metadata |

Trường `config_options` (2026-10-15): tuple `KEY=VALUE` áp vào YAML Stage 1 khi dựng mô hình
(`--stage1-options`, ví dụ `model.mhcac.num_common_tokens=14` cho checkpoint cũ). Kiểm dạng
`KEY=VALUE` trong `__post_init__`; vào `fingerprint_payload()` **chỉ khi khác rỗng**, cùng quy tắc
với `cutpoints`, nên vân tay của mọi run cũ không đổi.

## Calls / Called by

Gọi: stdlib.
Được gọi: `run_medgemma_qlora.py:42`; `fig9:101,112` (dual-import);
`tests/test_run_context.py`.

## Side effects

Không.

## Related tests

`tests/test_run_context.py`

## Developer notes

`fingerprint_payload()` là thứ cho phép truy vết một kết quả về đúng Stage-1 run
sinh ra nó. `thresholds` phải tiếp tục được copy vào mapping chỉ đọc; nếu giữ lại
dict từ caller, frozen dataclass vẫn có thể bị mutate gián tiếp. `cutpoints` chỉ
vào `fingerprint_payload()` khi khác rỗng, để mọi fingerprint/cache Stage-1 tính
trước khi có trường này giữ nguyên (`tests/test_cue_rule_cutpoints.py`).

← [training/](../../training/_index.md) · [HOME](../../../HOME.md)
