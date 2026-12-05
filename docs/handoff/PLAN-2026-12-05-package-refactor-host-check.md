# Kiểm bản tái cấu trúc 0.2.0 (`src/merit_cxr`) trên máy train

Viết 2026-12-05 (planner, máy phát triển, không GPU). Quyết định: D-032 trong `struct/project/_meta/DECISIONS.md`.

## Goal

Xác nhận ba điều trên máy train cho commit đã refactor (`2472605`, đang ở `origin/main`, hoặc commit `main` mới hơn khi chạy):

1. Bộ test chạy trên host không có test lỗi. Lần kiểm 2026-11-27 trên `53b86b2`: 1.244 đạt / 0 lỗi / 2 bỏ qua. Số test nay khác vì refactor thêm test.
2. Chấm lại OFF (`run_20261024_nomv`, phase1c best) trên val ở chế độ evaluate-only cho ra npz **trùng từng bit** với
   `val_predictions_epoch_best.npz` đã lưu (6/6 mảng), như lần kiểm 2026-11-27.
3. Adapter P2 sinh lại 20 study test của lượt G0 2026-10-28, **trùng 20/20 từng chữ** (dùng `env_config` v3, như `d029_g0v3.sh`).

Cả ba giống hệt lần kiểm D-029. Chỉ khác ở chỗ code đi qua shim và gói `merit_cxr`.

## Preconditions

- **PAPERR1 (`~/s2paperr1_20261204/`) đã chạy XONG, kể cả bước chấm điểm.** Không pull, không cài gì vào venv khi nó còn chạy.
  Kiểm: không còn process `run_medgemma_qlora` / `generate_stage2` / `score_`; `nvidia-smi` không còn app nào.
- `findmnt -no FSTYPE /mnt/drive1tb` = `ntfs3`.
- Venv `~/.venvs/meta-cxr-stage1-311` (torch 2.9.1+cu129).
- **Không `pip install -e .` vào venv dùng chung trong lần kiểm này.** Máy có nhiều checkout (`~/Meta-CXR`, `~/Meta-CXR-v3`,
  `~/Meta-CXR-d029`). Bản cài editable chỉ trỏ về MỘT checkout, nên chạy từ checkout khác sẽ âm thầm dùng code của checkout
  kia. `merit_cxr.runtime.config.find_repo_root` cũng ưu tiên vị trí file của gói, nên cả `configs/` cũng bị lấy nhầm. Lần
  kiểm này dùng `PYTHONPATH=$CO/src`, và bước 0 xác nhận gói được nạp từ đúng checkout.
- Thư mục đích chưa tồn tại: `~/check032_20261205`, `~/Meta-CXR-032`.

## Commands

Ghi script dưới đây vào `~/check032.sh` rồi chạy **một lần**:
`setsid nohup bash ~/check032.sh > ~/check032.out 2>&1 &`.

```bash
#!/bin/bash
# 0.2.0 host checks: (0) package resolves to this checkout, (1) host test suite,
# (2) OFF val bit for bit, (3) 20 Stage-2 test reports word for word. Aggregates only.
set -u
OUT=$HOME/check032_20261205
CO=$HOME/Meta-CXR-032
PY=$HOME/.venvs/meta-cxr-stage1-311/bin/python
B=$HOME/run_20261024_nomv
BD=$B/phase1c/mimic_cxr_full_blip2
LOG=$OUT/chain.log
abort(){ echo "ABORT: $* $(date)" | tee -a $LOG; exit 1; }
test ! -e $OUT || { echo "ABORT: $OUT exists"; exit 1; }
test ! -e $CO || { echo "ABORT: $CO exists"; exit 1; }
mkdir -p $OUT/ckpt
echo "start $(date)" >> $LOG
[ "$(findmnt -no FSTYPE /mnt/drive1tb)" = ntfs3 ] || abort "drive not ntfs3"
[ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] || abort "GPU busy"
ps -eo pid,args --no-headers | awk '$2 ~ /python/ && ($0 ~ /pretraining\.train/ || $0 ~ /run_medgemma_qlora/ || $0 ~ /generate_stage2/ || $0 ~ /lateral_lora_fit/ || $0 ~ /score_/) {f=1} END{exit !f}' && abort "job running"

git clone -q -b main https://github.com/minhphuong150505/MERIT-CXR.git $CO || abort clone
cp $HOME/Meta-CXR/configs/env_config.yaml $CO/configs/env_config.yaml || abort "env_config"
cd $CO || abort cd
echo "repo $(git log --oneline -1)" >> $LOG
export PYTHONPATH=$CO/src

# (0) the package must come from THIS checkout, and the CLI must start
$PY -c "import merit_cxr, sys; print(merit_cxr.__file__)" >> $LOG 2>&1 || abort "import merit_cxr"
grep -q "$CO/src/merit_cxr/__init__.py" $LOG || abort "merit_cxr resolved outside $CO"
$PY -m merit_cxr --help > /dev/null 2>&1 || abort "python -m merit_cxr --help"

# (1) host test suite, CPU only
CUDA_VISIBLE_DEVICES="" $PY -m pytest tests/ -p no:cacheprovider -rf > $OUT/pytest.log 2>&1
echo "pytest rc=$? $(tail -1 $OUT/pytest.log)" >> $LOG
grep '^FAILED' $OUT/pytest.log | sed 's/ - .*//' | cut -d: -f1 | sort | uniq -c >> $LOG

# (2) OFF val evaluate-only, compared bit for bit with the stored npz (same command as D-029 check)
cp $BD/checkpoint_best.pth $OUT/ckpt/checkpoint_best.pth || abort "copy"
cmp $BD/checkpoint_best.pth $OUT/ckpt/checkpoint_best.pth || abort "copy differs"
NOMV="run.phases.phase1b.model.multi_view=false run.phases.phase1b.model.loss.lambda_mpc=0.0 run.phases.phase1b.model.loss.lambda_view_consistency=0.0 run.phases.phase1c.model.multi_view=false run.phases.phase1c.model.loss.lambda_mpc=0.0 run.phases.phase1c.model.loss.lambda_view_consistency=0.0"
touch $OUT/.marker
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled $PY -m pretraining.train \
  --cfg-path pretraining/configs/mimic_cxr_full.yaml \
  --options run.phase=phase1c run.phase_root=$B run.evaluate=True run.save_predictions=True \
    run.output_dir=$OUT/eval run.resume_ckpt_path=$OUT/ckpt/checkpoint_best.pth \
    run.distributed=false run.world_size=1 "run.phases.phase1c.run.test_splits=[val]" $NOMV > $OUT/eval.log 2>&1
rc=$?
echo "eval rc=$rc $(date)" >> $LOG
if [ $rc -ne 0 ]; then grep -m1 -B2 -A20 -E "Error|Traceback" $OUT/eval.log | tail -25 >> $LOG; abort "eval rc=$rc"; fi
[ "$(grep -c 'Loading evaluation weights from' $OUT/eval.log)" -ge 1 ] || abort "no eval weights line"
V=$(find $OUT -name val_predictions_epoch_provided.npz -newer $OUT/.marker | head -1)
[ -n "$V" ] || abort "val npz missing"
$PY - "$V" "$BD/result/val_predictions_epoch_best.npz" >> $LOG 2>&1 <<'EOF'
import sys, numpy as np
a, b = np.load(sys.argv[1], allow_pickle=True), np.load(sys.argv[2], allow_pickle=True)
ka, kb = set(a.files), set(b.files)
print("npz keys only_new", sorted(ka - kb), "only_old", sorted(kb - ka))
bad = 0
for k in sorted(ka & kb):
    x, y = a[k], b[k]
    same = x.shape == y.shape and x.dtype == y.dtype and (np.array_equal(x, y) if x.dtype.kind != "f" else np.array_equal(x, y, equal_nan=True))
    if not same:
        bad += 1
        d = float(np.nanmax(np.abs(x.astype(float) - y.astype(float)))) if x.shape == y.shape and x.dtype.kind in "fiu" else None
        print(f"DIFF {k} shape {x.shape} vs {y.shape} max_abs {d}")
print(f"OFF_VAL {'BIT_IDENTICAL' if bad == 0 and ka == kb else 'DIFFERS'} ({len(ka & kb)} arrays, {bad} differ)")
EOF

# (3) 20 test reports, P2 adapter, v3 manifest (same as d029_g0v3.sh)
cp $HOME/Meta-CXR-v3/configs/env_config.yaml $CO/configs/env_config.yaml || abort "env_config v3"
CKPT=$HOME/run_20261005_paper/phase1c/mimic_cxr_full_blip2/checkpoint_best.pth
RUN=$HOME/stage2_p2_20261011
ADAPTER=$RUN/full/adapters/medgemma_qlora_meta_cxr_qformer_with_mhcac_prompt
CUDA_VISIBLE_DEVICES=0 PYTORCH_ALLOC_CONF=expandable_segments:True $PY scripts/generate_stage2_reports.py \
  --pipeline-mode meta_cxr_qformer_with_mhcac_prompt --prompt-style paper_context \
  --cue-rule cutpoints --threshold-path $CO/configs/stage1_cutpoints/run_20261005_paper.json --stage1-checkpoint "$CKPT" \
  --stage1-cache-dir "$OUT/cache_v3" --adapter "$ADAPTER" --split test --max-new-tokens 256 \
  --limit 20 --num-beams 4 --length-penalty 2.0 --output-dir "$OUT/g0_v3" > $OUT/g0_v3.log 2>&1
rc=$?
echo "gen rc=$rc $(date)" >> $LOG
if [ $rc -ne 0 ]; then grep -m1 -B2 -A20 -E "Error|Traceback" $OUT/g0_v3.log | tail -25 >> $LOG; abort "gen rc=$rc"; fi
$PY - <<'P' >> $LOG 2>&1
import json, os
H = os.path.expanduser("~")
new = [json.loads(l) for l in open(f"{H}/check032_20261205/g0_v3/generated_test.jsonl")]
old = [json.loads(l) for l in open(f"{H}/d029check_20261127/g0_v3/generated_test.jsonl")]
print("G0_V3 n", len(new),
      "keys_same_order", [r["sample_key"] for r in new] == [r["sample_key"] for r in old],
      "refs_same", [r["reference"] for r in new] == [r["reference"] for r in old],
      "identical_to_d029_g0v3", sum(x["generated"] == y["generated"] for x, y in zip(new, old)))
P
echo "CHECK032_DONE $(date)" >> $LOG
```

## Expected

- `chain.log`, bước (0): đường dẫn `.../Meta-CXR-032/src/merit_cxr/__init__.py`.
- `pytest rc=0`, dòng cuối `N passed, ... skipped`, không có dòng `FAILED`.
- `npz keys only_new [] only_old []` và `OFF_VAL BIT_IDENTICAL (6 arrays, 0 differ)`.
- `G0_V3 n 20 keys_same_order True refs_same True identical_to_d029_g0v3 20`.
  Mốc so sánh là đầu ra G0 v3 của lần kiểm 2026-11-27, bản đó đã trùng 20/20 với lượt G0 2026-10-28.
- Thời gian: test khoảng 1 phút, evaluate-only val khoảng 2–3 phút, 20 báo cáo khoảng 15 phút (lần 2026-11-27).

## Abort if

- Có `ABORT:` trong `chain.log`: dừng và báo lại, không chạy lại.
- Bước (0) trỏ ra ngoài `$CO`: môi trường có bản `merit_cxr` khác, ví dụ ai đó đã `pip install -e` từ checkout khác.
  Báo lại kết quả `pip show merit-cxr`.
- `OFF_VAL DIFFERS`, hoặc `identical_to_d029_g0v3` < 20: **không** sửa gì trên host. Gửi về các dòng `DIFF`, 20 dòng
  đầu `git diff 53b86b2 HEAD --stat -- src third_party pretraining training scripts`, cùng log của bước đó. Planner sẽ tìm
  nguyên nhân bằng cách so với kết quả so AST trong D-032.
- Có test lỗi: gửi tên test và dòng `E ` đầu tiên của mỗi test, không dán cả log.

Sau khi ba bước đạt, việc cài gói cho các checkout dùng hằng ngày là quyết định riêng của user. Hai cách:
- `pip install --no-deps --no-build-isolation -e ~/Meta-CXR` trong venv chung. Từ đó mọi checkout dùng code của `~/Meta-CXR`.
- Một venv riêng cho mỗi checkout. Hoặc giữ cách dùng `PYTHONPATH=<checkout>/src` như trong lần kiểm này.

Venv `~/.venvs/chexbert` cũng cần một trong hai cách đó cho `scripts/score_ce_chexbert.py`.
