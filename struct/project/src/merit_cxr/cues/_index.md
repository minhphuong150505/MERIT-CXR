# `src/merit_cxr/cues/`
> Cây gói `merit_cxr` từ 0.2.0 (refactor 2026-12-05, quyết định [D-032](../../../_meta/DECISIONS.md#d-032--tái-cấu-trúc-thành-gói-srcmerit_cxr-2026-12-05)). Mô tả một dòng lấy từ docstring của file. File có trang chi tiết thì có link; cột cuối là đường dẫn cũ, nay chỉ còn là shim.

← [`src/merit_cxr/`](../_index.md)

## File

| File | Mô tả | Trang chi tiết | Thay cho (shim) |
|---|---|---|---|
| `__init__.py` | Validation threshold calibration, cue decision rules, and R1 cue override recipes. | — | — |
| `build.py` | Stage-2 cues of PL studies from OFF + the lateral R1 residual, applied to each record's OWN Stage-1 logits. | [doc](build.py.doc.md) | `training/dataio/cue_override.py` |
| `calibrate.py` | Per-class decision thresholds, as the META-CXR paper fits them (Sec. V-C). | [doc](calibrate.py.doc.md) | `training/evaluation/threshold_calibration.py` |
| `calibrate_runner.py` | Fit the paper's per-class thresholds on the VALIDATION predictions. | [doc](calibrate_runner.py.doc.md) | `scripts/calibrate_thresholds.py` |
| `rules.py` | Three-class decision rules and Stage-2 abnormality cue formatting. | — | — |
