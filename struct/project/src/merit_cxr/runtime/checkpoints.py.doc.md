> **Vị trí từ 0.2.0 (2026-12-05):** `src/merit_cxr/runtime/checkpoints.py`. Trang này trước đây mô tả `training/torch_io.py`, nay chỉ còn là shim trỏ về module trên. Nội dung bên dưới viết trước refactor; tên hàm và hành vi không đổi (đã so AST), chỉ đường dẫn import đổi.

> Source: `training/torch_io.py` (26 dòng)
> Status: ✅ ACTIVE
> Last verified against source: 2026-08-12

# `training/torch_io.py`

## Purpose

`load_torch_checkpoint(path)` — một hàm, một việc.

## Why it exists

Docstring `:4` nói rõ: nó tồn tại **riêng** để load checkpoint dùng được ở cả hai
phía mà **không kéo theo `training/stage1/lavis_loader.py`** (thứ pull toàn bộ
stack Stage 1).

Đây là ví dụ nhỏ nhưng chuẩn về cách giữ ranh giới kiến trúc: tách phần chung
xuống một module không phụ thuộc.

## Status

```text
✅ ACTIVE
```

## Main function

`load_torch_checkpoint(path: str | Path)` (`:16`)

⚠ Xử lý `weights_only` / `map_location` ⚠ chi tiết cần đọc code — 26 dòng, đọc trực tiếp nhanh hơn.

## Calls / Called by

Gọi: `torch.load`.
Được gọi: `training/stage1/lavis_loader.py:32` · `training/trainer/checkpointing.py:23` ·
`fig9:102,113` (dual-import).

## Side effects

Đọc file từ đĩa; cấp phát tensor.

## Related tests

Gián tiếp qua `tests/test_trainer_resume.py`.

## Developer notes

**Đừng thêm import LAVIS vào file này.** Toàn bộ lý do nó tồn tại là để không có
import đó.

← [training/](../../../training/_index.md) · [HOME](../../../../HOME.md)


---

## Gộp từ trang cũ của `training/trainer/checkpointing.py`

> Source: `training/trainer/checkpointing.py` (120 dòng)
> Status: ❓ UNKNOWN — chỉ test import
> Last verified against source: 2026-08-12

# `training/trainer/checkpointing.py`

## Purpose

`CheckpointManager` — lưu/nạp trạng thái huấn luyện đầy đủ (model state qua
optimizer/scheduler + `TrainingState` + RNG) một cách **atomic**.

## ⚠ Không có caller production

Chỉ `tests/test_trainer_resume.py`. Stage 1 dùng `RunnerBase._save_checkpoint`;
Stage 2 dùng logic riêng trong `stage2_utils.py`.
[D-001](../../../_meta/DECISIONS.md#d-001--hạ-tầng-đã-viết-nhưng-chưa-nối-vào-pipeline).

## Status

```text
❓ UNKNOWN
```

## Main items

| Tên | Dòng | Vai trò |
|---|---|---|
| `atomic_save(payload, path)` | 29 | ★ Ghi tạm rồi rename — crash không để lại file hỏng |
| `CheckpointManager` | 37 | |
| `.state_path(subdir="")` | 48 | Đường dẫn `trainer_state.pt` |
| `.save(state, optimizer, scheduler, data_generator, subdir)` | 52 | Chụp RNG rồi ghi |
| `.load(...)` | 75 | Khôi phục; `FileNotFoundError` nếu không có |
| `.is_resumable(subdir)` | 110 | Kiểm nhanh |
| `.verify_resumable(required_files, subdir)` | 113 | Kiểm kỹ, nêu file thiếu |

`TRAINER_STATE_FILE = "trainer_state.pt"` (`:26`)

⚠ **Trùng tên với thứ Stage 2 kiểm** (`run_medgemma_qlora.py:183`, `:204`) — nhưng
file đó do `stage2_utils` ghi, **không phải** module này. Trùng tên, khác đường code.

## Calls / Called by

Gọi: `torch`, `training.torch_io.load_torch_checkpoint` (`:23`), `trainer.state` (`:24`).
Được gọi: **chỉ** `tests/test_trainer_resume.py`.

## Side effects

Ghi file (atomic). Không mutate model.

## Error / edge cases

Không có state để resume → `FileNotFoundError` (`:86`) · `verify_resumable` nêu
file thiếu · Không truyền optimizer → vẫn lưu được (có test)

## Related tests

`tests/test_trainer_resume.py` (309 dòng) — resume giữa epoch, subdir last/best,
thiếu optimizer, provenance

## Developer notes

Nếu thêm resume cho Stage 2, **dùng module này** thay vì viết mới — nó đã có test
đầy đủ và có `atomic_save`.

## Source relationships

- **Parent:** [`training/trainer/`](../../../training/trainer/_index.md)
- **Related:** [`state.py`](checkpoints.py.doc.md)

← [HOME](../../../../HOME.md)


---

## Gộp từ trang cũ của `training/trainer/state.py`

> Source: `training/trainer/state.py` (174 dòng)
> Status: ❓ UNKNOWN — chỉ test import
> Last verified against source: 2026-08-12

# `training/trainer/state.py`

## Purpose

`TrainingState` + `RngSnapshot` — trạng thái huấn luyện tuần tự hóa được, gồm cả
RNG để resume **tái lập bit-for-bit**.

## ⚠ Không có caller production

Xem [D-001](../../../_meta/DECISIONS.md#d-001--hạ-tầng-đã-viết-nhưng-chưa-nối-vào-pipeline).

## Status

```text
❓ UNKNOWN
```

## Main items

### `RngSnapshot` (`:32`)

| Method | Dòng | Vai trò |
|---|---|---|
| `.capture(data_generator=None)` | 42 | ★ Chụp RNG Python/NumPy/torch (+ generator của DataLoader) |
| `.restore(data_generator=None)` | 51 | Khôi phục |
| `.to_dict()` / `.from_dict(payload)` | 64, 74 | Tuần tự hóa |

**Đây là thứ hai hệ checkpoint kia không có.** Không chụp RNG thì resume cho kết
quả khác với run liền mạch, và không ai truy được vì sao.

### `TrainingState` (`:91`)

Trường: `epoch`, `micro_step`, `global_step`, `best_score`, `lower_is_better`,
`rng`, `provenance`.

| Method | Dòng | Vai trò |
|---|---|---|
| `.is_improvement(score)` | 104 | Theo `lower_is_better` |
| `.record_score(score)` | 107 | Cập nhật best, trả bool |
| `.should_stop(patience)` | 116 | Early stopping |
| `.to_dict()` / `.from_dict()` | 119, 133 | ⚠ `from_dict` **raise** với payload sai (có test) |

### `git_sha(default="unknown")` (`:78`) và `build_provenance(...)` (`:154`)

Gắn commit hash vào checkpoint. Sau này biết checkpoint sinh từ code nào.

## Calls / Called by

Gọi: `torch`, `random`, `numpy`, `subprocess` (git).
Được gọi: `trainer/checkpointing.py:24`; `tests/test_trainer_resume.py`.

## Side effects

`.restore()` **mutate RNG toàn cục**. `git_sha()` chạy subprocess.

## Error / edge cases

`from_dict` với payload thiếu/sai version → raise (`tests/test_trainer_resume.py:228-231`) ·
Ngoài git repo → `git_sha` trả `"unknown"`

## Related tests

`tests/test_trainer_resume.py` — `RngSnapshot.capture`, `lower_is_better`,
`from_dict` raise, provenance

## Developer notes

`micro_step` **và** `global_step` là hai thứ khác nhau — cái đầu đếm microbatch,
cái sau đếm optimizer update. Resume giữa epoch cần cả hai.

## Source relationships

- **Parent:** [`training/trainer/`](../../../training/trainer/_index.md)
- **Related:** [`checkpointing.py`](checkpoints.py.doc.md)

← [HOME](../../../../HOME.md)
