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
