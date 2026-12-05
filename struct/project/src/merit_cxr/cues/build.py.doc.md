> **Vị trí từ 0.2.0 (2026-12-05):** `src/merit_cxr/cues/build.py`. Trang này trước đây mô tả `training/dataio/cue_override.py`, nay chỉ còn là shim trỏ về module trên. Nội dung bên dưới viết trước refactor; tên hàm và hành vi không đổi (đã so AST), chỉ đường dẫn import đổi.

# training/dataio/cue_override.py

numpy + stdlib, opt-in 2026-11-07/08 (user-approved). Cue P/N/U của study PL từ OFF + R1 lateral, tính trên logit của CHÍNH
bản ghi giai đoạn 2 (bản ghi train mã hoá từ ảnh có augmentation nên không dùng được xác suất OFF sạch).

- `load_override(path)`: npz từ [`scripts/r1_stage2_cues.py`](../../../scripts/r1_stage2_cues.py.doc.md) — `keys`
  (`blake2b(dicom, 12)`), `pl_row`, `names`, `l_probs [k, n_pl, F, 3]`, `A [k, F]`, `B [k, F, 3]`, `off_cut`, `r1_cut`.
- `record_key(record)` = `sample_key_for(image_path)`.
- `r1_probs(p, l, A, B)`: TB theo seed của `softmax(log p + A log l + B)` (giống `residual_stack.apply_r1`).
- `apply_r1_cues(records, override, findings)`: mỗi bản ghi phải có khoá; bản ghi ngoài PL không đụng; bản ghi PL: kiểm tra cue
  hiện có = cutpoint OFF trên p (≥ `MIN_AGREEMENT` 0,99 ô, nếu không SystemExit), rồi thay bằng cue R1. Trả số đếm.

Caller: `training/run_medgemma_qlora.py` (`attach_prompt_inputs`, trước oracle_mix), `scripts/generate_stage2_reports.py`
(`apply_cue_override`). Test: `tests/test_cue_override.py`.

## Ngưỡng Eq. 22 (2026-12-04, opt-in)
npz có `off_thr` / `r1_thr` `[F, 3]` thay cho `off_cut` / `r1_cut`, từ
[`scripts/r1_eq22_cues.py`](../../../scripts/r1_eq22_cues.py.doc.md), dùng với `--cue-rule paper_thresholds`.
- `load_override(path, cue_rule)`: từ chối npz dựng cho luật khác.
- `eq22_codes(p, thr)`: lớp có biên lớn nhất trên ngưỡng, `ABSTAIN` nếu không lớp nào đạt (bệnh không được liệt kê); NaN = lớp
  không bao giờ được chọn. Trùng `threshold_calibration.apply_thresholds` (test).
- Độ khớp và số ô đổi đếm theo từng bệnh, "không liệt kê" là một trạng thái; với cutpoint, số đếm như cũ.
