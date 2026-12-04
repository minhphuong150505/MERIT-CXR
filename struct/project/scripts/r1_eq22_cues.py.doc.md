# scripts/r1_eq22_cues.py

CPU, opt-in 2026-12-04. Đổi ba npz cue R1 (val / train / test) của [`r1_stage2_cues.py`](r1_stage2_cues.py.doc.md) từ cutpoint sang
ngưỡng Eq. 22 của bài báo, cho `--cue-rule paper_thresholds`. Công thức R1 chép từng bit; chỉ ngưỡng đổi.

- `threshold_array`: file ngưỡng -> `[F, 3]` theo `CLASS_NAMES`.
- `fit_r1_thresholds`: xác suất R1 trên val PL, kiểm cutpoint fit lại trùng `r1_cut` (chứng minh hàng khớp), rồi Eq. 22.
- `main`: kiểm ba npz cùng công thức, view map cùng nhóm PL, file Eq. 22 của OFF trùng bản fit lại; ghi `<prefix>_{val,train,test}.npz`
  và `<prefix>.json` (số đếm). Từ chối ghi đè. Không đọc nhãn train / test.

Callee: [`cue_override`](../training/dataio/cue_override.py.doc.md), `threshold_calibration`, `view_keys`. Test: `tests/test_r1_eq22_cues.py`.
