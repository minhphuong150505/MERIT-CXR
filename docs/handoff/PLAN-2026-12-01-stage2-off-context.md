# PLAN 2026-12-01 — Stage 2 có ngữ cảnh trên Stage 1 OFF, không R1 (đo đóng góp của các thay đổi Stage 2)

User yêu cầu 2026-12-01: nối OFF vào Stage 2 có ngữ cảnh để đánh giá mức đóng góp của các thay đổi Stage 2 của user. Quy
tắc đọc dưới đây chốt TRƯỚC khi có số.

## Ba lượt cùng Stage 1 OFF (`run_20261024_nomv`), cùng test 2.800, ghép cặp theo `sample_key`

| lượt | Stage 2 | cue | khác lượt mới (OFFCTX) ở |
|---|---|---|---|
| **OFFCTX (lượt này)** | công thức P2: `paper_context`, `oracle_mix` 0,2, lr 3e-4, LoRA r8/a16, 2 epoch | cutpoint của OFF | — |
| PAPER (`~/s2paper_20261130`) | cấu hình bài báo: `paper`, cue lúc train từ MHCAC, lr 1e-4, LoRA r8/a16, 2 epoch | Eq. 22 của OFF | các thay đổi Stage 2 của user |
| MAIN (`~/s2main_20261127`, D-031) | như OFFCTX | cutpoint + R1 trên study PL | chỉ có R1 |

- **Đóng góp của các thay đổi Stage 2 = OFFCTX − PAPER.** Đây là cả GÓI: thêm indication + FINDINGS lần trước, cue
  `oracle_mix` lúc train, lr 3e-4, luật cue cutpoint thay Eq. 22. Lượt này không tách được từng phần trong gói.
- **Đóng góp của R1 vào Stage 2 = MAIN − OFFCTX.** Hai lượt chỉ khác cue R1 (train / val / test). Cùng seed 16, cùng
  checkpoint, cùng file cutpoint, và YAML Stage 1 được `touch -r` theo checkout của MAIN (nội dung đã kiểm trùng), nên
  `cohort_id` và lượt bốc `oracle_mix` trùng MAIN; R1 chỉ đổi cue của phần 20% giữ cue mô hình lúc train, và cue lúc test.

## Chạy

`~/s2offctx_chain.sh`, output `~/s2offctx_20261201/`, checkout mới `~/Meta-CXR-s2offctx`, log `~/s2offctx_20261201.log`.
Lệnh train = lệnh của `~/s2main_chain.sh` bỏ `--cue-override-train/val`; sinh test beam 4 / lp 2 và greedy, `--limit 0`,
không `--cue-override`. Ước tính ~49 giờ train + ~5 giờ sinh và chấm (như MAIN).

**Kiểm (dừng nếu sai):** GPU rảnh và không job nào chạy; file cutpoint và nội dung YAML trùng checkout của MAIN, kích
thước + mtime YAML trùng sau `touch -r`; manifest v3; Stage-1 load `unexpected=0`; KHÔNG có dòng "R1 override" lúc train và
KHÔNG có "[cues] override" lúc sinh; adapter có `adapter_model.safetensors` + `img_proj.pt`; mỗi lượt sinh 2.800, 0 lỗi; log
kết thúc `S2OFFCTX_ALL_DONE`.

## Quy tắc đọc (chốt trước)

Lượt mô tả, không có luật qua / không qua. Báo cáo giao thức bài báo và CheXbert micro / macro F1-14, F1-5; hiệu ghép cặp,
bootstrap 2.000, baseline OFFCTX beam. Một hiệu chỉ được đọc là đóng góp khi CI loại 0 VÀ vượt NB Stage 2 (BERTScore 0,0054,
CheXbert micro F1-14 0,0192; một seed mỗi lượt). Hiệu trong NB = "không phân biệt được". Không đổi D-031.
