# PLAN 2026-12-04 — Stage 2 cấu hình bài báo (không ngữ cảnh), Stage 1 = OFF + R1 ("PAPERR1")

User duyệt 2026-12-04: cách A (cue Eq. 22 như bài báo, tính trên OFF + R1) và gần 2 ngày GPU. Quy tắc đọc dưới đây chốt
TRƯỚC khi có số train / test.

## Cấu hình = lượt PAPER (`plan-2026-11-30-stage2-paper-repro.md`), chỉ thêm R1

Giống PAPER từng cờ: `meta_cxr_qformer_with_mhcac_prompt`, `--prompt-style paper` (không indication, không FINDINGS lần trước),
`--cue-rule paper_thresholds`, `--train-cues predicted`, LoRA r8/a16, lr 1e-4, 2 epoch, batch 2 × 8, seed 16, chọn epoch
theo val loss, manifest v3, beam 4 / lp 2 và greedy. Stage 1 OFF (`run_20261024_nomv` phase1c best), soft token của OFF.

**Khác duy nhất:** cue P/N/U của study có ảnh thẳng + ảnh nghiêng (PL) lấy từ OFF + R1, ở cả train, val và test.

- Công thức R1 (A, B, chuyên gia L) chép từng bit từ pipeline chính (`~/r1s2b_20261108/r1_{train,val}.npz`,
  `~/s2main_20261127/r1_test.npz`). `scripts/r1_eq22_cues.py` chỉ thay ngưỡng: Eq. 22 fit lại trên 797 study PL của val dưới
  OFF + R1. Study ngoài PL giữ ngưỡng Eq. 22 của OFF. Nhãn train / test không được đọc.
- Nên "R1" ở đây gồm cả ngưỡng riêng cho nhóm PL, như cutpoint R1 của pipeline chính; lượt này không tách hai phần.
- Đã chạy trên val (CPU, 2026-12-04): cutpoint R1 fit lại trùng công thức, Eq. 22 của OFF trùng file tracked. 1.314 ô đổi ở
  482 / 797 study PL; mỗi study liệt kê 3,07 dương tính (OFF 2,51), 0,95 không chắc (0,72).

## Chạy

`~/s2paperr1_chain.sh` (bản trên host), output `~/s2paperr1_20261204/`, checkout `~/Meta-CXR-s2paperr1`, log
`~/s2paperr1_20261204.log`. Thứ tự: dựng npz → smoke (200 / 20 / 10) → train → sinh beam, greedy → chấm.

**Kiểm (dừng nếu sai):** GPU rảnh, không job nào chạy; ổ `ntfs3`; nội dung + mtime YAML Stage 1 trùng checkout của PAPER
(`touch -r`); file Eq. 22 trùng của PAPER; manifest v3; record Stage 1 của smoke (soft token, logit, cue trước R1) trùng từng
bit với smoke của PAPER; log có "train R1 override" và "val R1 override", khớp OFF >= 0,99; sinh có "[cues] override"; adapter
r 8 / alpha 16 / prompt `paper`; Stage-1 load `unexpected=0`; mỗi lượt sinh `n_written 2800`, `n_failed 0`; log kết thúc
`S2PAPERR1_ALL_DONE`. Không resume giữa epoch.

## Quy tắc đọc (chốt trước)

Câu hỏi: khi Stage 2 không đọc ngữ cảnh, cue từ nhánh lateral có làm báo cáo tốt hơn không?
**PAPERR1 − PAPER, beam, test 2.800, ghép cặp theo `sample_key`, bootstrap 2.000.**

- Chỉ số quyết định: CheXbert micro F1-14 và BERTScore. Một chỉ số được đọc là R1 có đóng góp khi CI dưới > 0 VÀ hiệu vượt
  NB Stage 2 (CheXbert micro F1-14 0,0192; BERTScore 0,0054). CI trên < 0 và vượt NB = R1 làm kém đi. Còn lại = không phân
  biệt được. Các chỉ số khác, greedy, và riêng nhóm PL chỉ mô tả.
- NB đo ở ngân sách pilot, công thức có ngữ cảnh; lượt này một seed. Nêu cả hai khi báo số.
- Lượt thứ ba có R1 trong Stage 2 (bước B và MAIN − OFFCTX đều không vượt NB). Không đổi D-031 theo lượt này; muốn đổi phải hỏi user.
- Không nói "nhánh lateral đọc được ảnh nghiêng": Bước 3 chỉ xác lập được "thêm mô hình thứ hai" (PARTIAL).
- So với MAIN và bài báo: mô tả. Khác MAIN ở nhiều điểm cùng lúc.

## Execution report (2026-12-06)

Chuỗi chạy 2026-12-04 15:55 → 2026-12-06 09:43 (`S2PAPERR1_ALL_DONE`), checkout `f171e72`, không restart.

**Kiểm:** đều qua. Smoke: record Stage 1 trùng PAPER (157 / 15 / 8). Adapter r 8 / alpha 16 / prompt `paper`. Train override
91.528 record PL (55.339 đổi), val 714 (419 đổi), khớp OFF 1,0. Test override 1.088 record PL, 929 đổi, 2.625 ô, khớp OFF 1,0
(beam và greedy). Stage-1 load `unexpected=0`. Beam và greedy đều `n_written 2800`, `n_failed 0`. Val loss epoch 1 1,04464 →
epoch 2 **1,03128** (giữ epoch 2; PAPER 1,03259). PAPERbeam chấm lại trùng số đã ghi của PAPER.

**Test, n = 2.800, beam 4 / lp 2** (giao thức bài báo; CheXbert = `f1chexbert`):

| | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | BERTScore | CheXbert micro F1-14 | macro F1-14 | micro F1-5 | macro F1-5 |
|---|---|---|---|---|---|---|---|---|---|---|
| PAPER | 0,363 | 0,100 | 0,143 | 0,268 | 0,160 | 0,371 | 0,4931 | 0,3176 | 0,5429 | 0,4752 |
| **PAPERR1** | 0,371 | 0,104 | 0,145 | 0,269 | 0,146 | 0,375 | 0,4995 | 0,3240 | 0,5481 | 0,4799 |
| MAIN (mô tả) | 0,442 | 0,196 | 0,194 | 0,358 | 0,437 | 0,471 | 0,5645 | 0,4268 | 0,6069 | 0,5359 |

Greedy: PAPERR1 0,241 / 0,064 / 0,113 / 0,240 / 0,107 / 0,329, CheXbert micro F1-14 0,4121 (PAPER greedy 0,228 / 0,061 / 0,110 /
0,236 / 0,101 / 0,322, 0,3950).

**PAPERR1 − PAPER, beam, ghép cặp, bootstrap 2.000:**

| Chỉ số | Hiệu [CI 95%] | NB | Đọc |
|---|---|---|---|
| **BERTScore** | +0,0038 [+0,0005, +0,0072] | 0,0054 | CI dưới > 0 nhưng dưới NB → **không phân biệt được** |
| **CheXbert micro F1-14** | +0,0064 [−0,0009, +0,0137] | 0,0192 | CI chứa 0 → **không phân biệt được** |
| CheXbert macro F1-14 | +0,0064 [−0,0040, +0,0170] | — | mô tả |
| CheXbert micro / macro F1-5 | +0,0052 / +0,0047, CI chứa 0 | — | mô tả |
| BLEU-4 | +0,0021 [−0,0004, +0,0047] | — | mô tả |
| ROUGE-L | +0,0010 [−0,0017, +0,0036] | — | mô tả |
| CIDEr | −0,0140 [−0,0293, +0,0004] | — | mô tả |

419 / 2.800 báo cáo trùng từng chữ giữa hai lượt.

Nhóm PL (n = 1.088, chỉ mô tả): BERTScore +0,0023 [−0,0023, +0,0070], CheXbert micro F1-14 +0,0193 [+0,0059, +0,0335],
macro F1-14 +0,0113 [−0,0128, +0,0361], CIDEr −0,0256 [−0,0526, −0,0029]. Đây là nhóm duy nhất cue bị đổi, nên hiệu CheXbert ở
đây lớn hơn hiệu toàn test khoảng 2,6 lần, đúng như pha loãng 1.088 / 2.800. Chỉ là số mô tả, không phải bằng chứng.

**Kết luận theo quy tắc chốt trước:** cả hai chỉ số quyết định đều **không phân biệt được**. Khi Stage 2 không đọc ngữ cảnh,
cue từ OFF + R1 chưa cho thấy báo cáo tốt hơn vượt mức nhiễu seed. Đây là lượt thứ ba cùng kết luận (bước B, MAIN − OFFCTX).
Hướng của các hiệu hầu hết dương, trừ CIDEr. Một seed; NB đo ở ngân sách pilot với công thức có ngữ cảnh. D-031 không đổi.
Không nói nhánh lateral "đọc được ảnh nghiêng".

So với bài báo (mô tả): PAPERR1 vẫn dưới META-CXR (0,390 / 0,102 / 0,173 / 0,280 / 0,291 / 0,426) ở mọi chỉ số trừ BLEU-4
(0,104 so với 0,102).

Số liệu trên host: `~/s2paperr1_20261204/score/{paper_protocol,ce_chexbert}{,_pl}.json`. Không file nào trong đó được commit.
