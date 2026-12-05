> Source: `training/evaluation/` (18 file Python)

> ⚠ **Từ 0.2.0 (2026-12-05), 17 file trong thư mục này chỉ còn là shim** (`sys.modules` trỏ sang module mới; lệnh cũ vẫn chạy). Tài liệu chi tiết đã dời về đường dẫn mới, xem [D-032](../../_meta/DECISIONS.md#d-032--tái-cấu-trúc-thành-gói-srcmerit_cxr-2026-12-05). Phần mô tả bên dưới viết trước refactor; link tới trang file đã được trỏ sang vị trí mới.

Thư mục này không còn file nào chứa code thật.
>
> | Shim | Module thật |
> |---|---|
> | `baselines.py` | [`src/merit_cxr/evaluation/baselines.py`](../../src/merit_cxr/evaluation/baselines.py.doc.md) |
> | `bootstrap.py` | [`src/merit_cxr/evaluation/bootstrap.py`](../../src/merit_cxr/evaluation/bootstrap.py.doc.md) |
> | `classification_metrics.py` | [`src/merit_cxr/evaluation/classification.py`](../../src/merit_cxr/evaluation/classification.py.doc.md) |
> | `clinical.py` | [`src/merit_cxr/evaluation/chexbert.py`](../../src/merit_cxr/evaluation/chexbert.py.doc.md) |
> | `config.py` | [`src/merit_cxr/evaluation/config.py`](../../src/merit_cxr/evaluation/config.py.doc.md) |
> | `counterfactual.py` | [`src/merit_cxr/evaluation/counterfactual.py`](../../src/merit_cxr/evaluation/counterfactual.py.doc.md) |
> | `error_analysis.py` | [`src/merit_cxr/evaluation/error_analysis.py`](../../src/merit_cxr/evaluation/error_analysis.py.doc.md) |
> | `explanation_metrics.py` | [`src/merit_cxr/evaluation/explanation.py`](../../src/merit_cxr/evaluation/explanation.py.doc.md) |
> | `generation_metrics.py` | [`src/merit_cxr/evaluation/nlg.py`](../../src/merit_cxr/evaluation/nlg.py.doc.md) |
> | `paper_protocol.py` | [`src/merit_cxr/evaluation/paper_protocol.py`](../../src/merit_cxr/evaluation/paper_protocol.py.doc.md) |
> | `perturbations.py` | [`src/merit_cxr/evaluation/perturbations.py`](../../src/merit_cxr/evaluation/perturbations.py.doc.md) |
> | `report_writer.py` | [`src/merit_cxr/evaluation/tables.py`](../../src/merit_cxr/evaluation/tables.py.doc.md) |
> | `schemas.py` | [`src/merit_cxr/schemas.py`](../../src/merit_cxr/schemas.py.doc.md) |
> | `subgroup_analysis.py` | [`src/merit_cxr/evaluation/subgroup_analysis.py`](../../src/merit_cxr/evaluation/subgroup_analysis.py.doc.md) |
> | `threshold_calibration.py` | [`src/merit_cxr/cues/calibrate.py`](../../src/merit_cxr/cues/calibrate.py.doc.md) |
> | `view_keys.py` | [`src/merit_cxr/evaluation/view_keys.py`](../../src/merit_cxr/evaluation/view_keys.py.doc.md) |
> | `visualization.py` | [`src/merit_cxr/evaluation/visualization.py`](../../src/merit_cxr/evaluation/visualization.py.doc.md) |

> Status: ✅ ACTIVE
> Last verified against source: 2026-09-29

# `training/evaluation/`

## Purpose

Toàn bộ evaluator cho **cả hai Stage**. Nguyên tắc thiết kế trung tâm:

> **Classification/generation đọc file kết quả đã lưu — không cần model, không
> cần GPU, không cần dataset.** XAI là ngoại lệ có chủ đích: module metric vẫn
> thuần NumPy, nhưng `scripts/evaluate_explanation.py` phải tạo CAM từ đồ thị
> autograd sống.

Chấm lại không được tốn một GPU-hour nào.

⚠⚠ **Ba lớp, không nhị phân (D-023, 2026-09-29).** `label_framing.py` và
`uncertain_policy.py` đã XÓA; lõi phân loại chấm theo giao thức bài báo; hai bảng
nhị phân của chính bài báo nằm ở `paper_protocol.py`.

⚠ **Không có thư mục top-level `evaluation/`.** Tài liệu cũ nào nhắc tới
`evaluation/eval_final_200.py` đều đã lỗi thời.

## Role in project

```text
Stage 1 → .npz ──► evaluate_stage1.py ──► metrics (ba lớp, paper)
   val .npz ──► calibrate_thresholds.py ──► ngưỡng theo lớp (prompt Stage 2)
Stage 2 → .jsonl ─────────────────────────► evaluate_stage2.py ──► metrics
Stage 1 checkpoint + split ───────────────► evaluate_explanation.py ──► XAI
```

## Parent

[`training/`](../_index.md)

## Children

### Lõi — chỉ cần numpy

| Module | LOC | Doc | Vai trò |
|---|---|---|---|
| `schemas.py` | 334 | [📄](../../src/merit_cxr/schemas.py.doc.md) | `ClassificationPredictions`, `load_generation_records`, `CLASS_NAMES` |
| `classification_metrics.py` | 347 | [📄](../../src/merit_cxr/evaluation/classification.py.doc.md) | ★ Giao thức bài báo: weighted P/R/F1 ba lớp, F1 5 bệnh, AUROC theo lớp |
| `threshold_calibration.py` | 160 | [📄](../../src/merit_cxr/cues/calibrate.py.doc.md) | Ngưỡng theo (bệnh, lớp), Eq. 22 — **chỉ validation** |
| `view_keys.py` | 160 | [📄](../../src/merit_cxr/evaluation/view_keys.py.doc.md) | Key frontal/lateral theo study, nhóm PL/F1/other, ghép lượt lateral với npz frontal (2026-11-04) |
| `paper_protocol.py` | 139 | [📄](../../src/merit_cxr/evaluation/paper_protocol.py.doc.md) | Bảng 4 (CheXpert, Eq. 21) và Bảng 3 (CE) — hai chỗ nhị phân của bài báo |
| `baselines.py` | 127 | [📄](../../src/merit_cxr/evaluation/baselines.py.doc.md) | Baseline ba lớp |
| `bootstrap.py` | 221 | [📄](../../src/merit_cxr/evaluation/bootstrap.py.doc.md) | Khoảng tin cậy |
| `generation_metrics.py` | 437 | [📄](../../src/merit_cxr/evaluation/nlg.py.doc.md) | BLEU, ROUGE-L (tự implement), `normalize`, `tokenize` |
| `error_analysis.py` | 356 | [📄](../../src/merit_cxr/evaluation/error_analysis.py.doc.md) | Per-sample; → `safety/claims.py` |
| `subgroup_analysis.py` | 215 | [📄](../../src/merit_cxr/evaluation/subgroup_analysis.py.doc.md) | Phân tích theo nhóm |
| `report_writer.py` | 423 | [📄](../../src/merit_cxr/evaluation/tables.py.doc.md) | Xuất markdown + json |
| `clinical.py` | 185 | [📄](../../src/merit_cxr/evaluation/chexbert.py.doc.md) | ⚠ Luôn báo unavailable — xem dưới |
| `explanation_metrics.py` | — | [📄](../../src/merit_cxr/evaluation/explanation.py.doc.md) | Eq. (7)–(9), thuần NumPy; tách lung/bbox bắt buộc |

### Có điều kiện / chưa nối

| Module | Status | Lý do |
|---|---|---|
| `visualization.py` (336) | 🟡 | Import trễ ở `evaluate_stage1.py:294`; cần extra `eval-plots` |
| `config.py` (238) | ❓ | Chỉ test import — [D-001](../../_meta/DECISIONS.md#d-001--hạ-tầng-đã-viết-nhưng-chưa-nối-vào-pipeline) |
| `counterfactual.py` (268) | ❓ | Chỉ test |
| `perturbations.py` | ❓ | Chỉ `counterfactual.py` + test |

## ⚠ Chỉ số lâm sàng — quy tắc không thương lượng

CheXbert, RadGraph, RadCliQ, RadFact **cố ý không cài được** như extras: chúng là
research code sau license riêng, không phải pin tái lập được.

`clinical.py` raise:
- `MissingOptionalDependency` — **nêu tên package** thiếu
- `NotImplementedError` — package có nhưng adapter chưa validate với điểm tham
  chiếu công bố

> **Chỉ số lâm sàng thiếu được báo là "unavailable", KHÔNG BAO GIỜ là điểm 0.**
> Và BLEU/ROUGE **không được** trình bày như độ chính xác lâm sàng — chúng đo
> trùng lặp từ ngữ, không đo đúng/sai y khoa.

## Main responsibilities

1. Đọc `.npz` / `.jsonl` thành schema có kiểu.
2. Tính chỉ số phân loại và sinh ngôn ngữ.
3. Calibrate threshold **chỉ trên validation**.
4. Bootstrap khoảng tin cậy.
5. Xuất báo cáo markdown + json.
6. **Từ chối** bịa chỉ số lâm sàng.
7. Tính XAI metric theo từng `mask_source`, không tạo aggregate lung+bbox.

## Entry points

Không có. Được `scripts/evaluate_stage*.py` và `calibrate_thresholds.py` gọi.

## Dependencies

| Nhóm | Cần gì |
|---|---|
| Lõi | chỉ `numpy` |
| `visualization.py` | extra `eval-plots` (matplotlib) |
| METEOR / CIDEr / BERTScore | extra `eval-generation` |
| `clinical.py` | **cố ý không có** |
| `error_analysis.py` | `safety/claims.py` |

## Used by

`scripts/evaluate_stage1.py`, `scripts/evaluate_stage2.py`,
`scripts/evaluate_explanation.py`, `scripts/calibrate_thresholds.py`, và ⚠
`model/lavis/tasks/image_text_pretrain.py:223,259`
(**import trễ trong hàm** — tạo phụ thuộc ngược `model/lavis/` → `training/`).

## Execution flow

Xem [CALL_GRAPH.md §4](../../_meta/CALL_GRAPH.md#4-evaluation--top-down).

## Important configurations

| Tham số | Nguồn | Ghi chú |
|---|---|---|
| `--objective f1` | CLI | Mục tiêu calibrate |
| `--uncertain-policy` | CLI | prod: `ignore_uncertain` |
| `--min-positive 20` | CLI | Bệnh lý <20 positive giữ threshold 0.5 |
| `--metrics bleu,rouge,…` | CLI | Chọn chỉ số Stage 2 |
| `--skip-clinical-metrics` | CLI | Bỏ qua adapter lâm sàng |
| `--bootstrap-samples` | CLI | Số lần lấy mẫu lại |

## Status

```text
✅ ACTIVE — 12 module lõi
🟡 CONDITIONAL — visualization.py
❓ UNKNOWN — config.py, counterfactual.py, perturbations.py
```

## Notes

- **Threshold chỉ calibrate trên validation**, rồi mới áp lên test. Làm ngược lại
  là rò rỉ test set.

- XAI report không có trường `overall`: `mask_source=0` chỉ chứng minh saliency
  ở trong phổi; chỉ `mask_source=1` với bbox MS-CXR mới là bằng chứng định vị ổ
  bệnh. Annotation coverage của nhóm lung là `null/unavailable`, không phải 0.

- `--min-positive 20`: calibrate trên quá ít mẫu positive chỉ là overfit vào nhiễu.

- `error_analysis.py` là **nơi duy nhất ngoài test** dùng `safety/` — cụ thể là
  `safety/claims.py`. Phần còn lại của `safety/` chưa được nối.

- ⚠ `docs/evaluator_audit.md` và `docs/evaluator_validation.md` (removed 2026-12-01) là **biên bản tại
  một thời điểm**. Kiểm lại với code trước khi trích dẫn.

## Related documentation

[PIPELINES.md → P4, P5](../../_meta/PIPELINES.md#p4--evaluation-stage-1) ·
[PROJECT_OVERVIEW.md §5](../../_meta/PROJECT_OVERVIEW.md#5-đánh-giá) ·
[`scripts/_index.md`](../../scripts/_index.md) · [`safety/_index.md`](../../safety/_index.md)

← [`training/`](../_index.md) · [HOME](../../../HOME.md)
