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

## Execution report (GPU 2026-12-01 19:05 → 2026-12-04 01:26, `~/s2offctx_20261201/`)

Checkout `~/Meta-CXR-s2offctx` ở `210e416`. **Mọi kiểm đều qua:** Stage-1 load `unexpected=0`; 0 dòng "R1 override" lúc train, 0
dòng "[cues] override" lúc sinh; mỗi lượt sinh `n_written 2800`, `n_failed 0`; log kết thúc `S2OFFCTX_ALL_DONE`. Số ô cue
`oracle_mix` lấy từ nhãn thật / từ mô hình trùng MAIN (1.747.713 / 467.097).

Train 49h18m: epoch 1 train 1,01207 / val 0,98109; **epoch 2 train 0,84185 / val 0,94875 (giữ epoch 2)**; MAIN 0,94892. Sinh beam
2h57m, greedy 1h50m.

**Test n = 2.800, giao thức bài báo:**

| | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | BERTScore | CheXbert micro F1-14 | macro F1-14 | micro F1-5 | macro F1-5 |
|---|---|---|---|---|---|---|---|---|---|---|
| PAPER, beam | 0,363 | 0,100 | 0,143 | 0,268 | 0,160 | 0,371 | 0,4931 | 0,3176 | 0,5429 | 0,4752 |
| **OFFCTX, beam 4 / lp 2** | 0,441 | 0,195 | 0,193 | 0,357 | 0,431 | 0,469 | 0,5562 | 0,4269 | 0,5986 | 0,5357 |
| MAIN (D-031), beam | 0,442 | 0,196 | 0,194 | 0,358 | 0,437 | 0,471 | 0,5645 | 0,4268 | 0,6069 | 0,5359 |
| OFFCTX, greedy | 0,380 | 0,172 | 0,180 | 0,356 | 0,372 | 0,477 | 0,5558 | 0,4206 | 0,5981 | 0,5329 |
| MAIN, greedy | 0,380 | 0,171 | 0,180 | 0,355 | 0,366 | 0,476 | 0,5662 | 0,4297 | 0,6056 | 0,5392 |

**Hiệu ghép cặp, beam, bootstrap 2.000:**

| | OFFCTX − PAPER (gói thay đổi Stage 2) | MAIN − OFFCTX (R1) |
|---|---|---|
| BERTScore | +0,0978 [+0,0923; +0,1039] | +0,0019 [−0,0014; +0,0050] |
| ROUGE-L | +0,0889 [+0,0838; +0,0944] | +0,0014 [−0,0017; +0,0043] |
| BLEU-4 | +0,0967 [+0,0908; +0,1024] | +0,0005 [−0,0030; +0,0039] |
| CIDEr | +0,2711 [+0,2406; +0,3045] | +0,0060 [−0,0227; +0,0354] |
| CheXbert micro F1-14 | +0,0631 [+0,0522; +0,0744] | +0,0083 [+0,0010; +0,0156] |
| CheXbert macro F1-14 | +0,1094 [+0,0933; +0,1260] | −0,0002 [−0,0119; +0,0118] |
| CheXbert micro F1-5 | +0,0557 [+0,0417; +0,0704] | +0,0084 [−0,0013; +0,0181] |
| CheXbert macro F1-5 | +0,0606 [+0,0432; +0,0795] | +0,0001 [−0,0120; +0,0130] |

**Đọc (theo quy tắc chốt trước):**
- **Gói thay đổi Stage 2 có đóng góp:** mọi CI loại 0; BERTScore và CheXbert micro F1-14 vượt NB (0,0054 / 0,0192) nhiều lần. Đây là
  hiệu của cả gói (indication + FINDINGS lần trước, `oracle_mix`, lr 3e-4, cutpoint thay Eq. 22); không quy được cho từng phần.
- **R1 trong Stage 2: không phân biệt được.** CheXbert micro F1-14 có CI loại 0 nhưng +0,0083 nhỏ hơn NB 0,0192; BERTScore và các
  chỉ số còn lại có CI chứa 0. Một seed mỗi lượt.
- D-031 không đổi. Model đọc thêm ngữ cảnh nên không cùng điều kiện với bài báo.
Chỉ số tổng hợp: `~/s2offctx_20261201/score/{paper_protocol,ce_chexbert}.json` trên máy train.
