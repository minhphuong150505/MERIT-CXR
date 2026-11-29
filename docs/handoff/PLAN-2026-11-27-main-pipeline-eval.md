# PLAN 2026-11-27 — số chính cho pipeline OFF + residual lateral R1 (D-029)

User duyệt 2026-11-27 ("làm cả 2 đi"): (1) bảng Stage 1 đầy đủ của OFF + R1, (2) Stage 2 đầy đủ trên Stage 1 của
pipeline chính rồi chấm test một lần. Quy tắc đọc dưới đây chốt TRƯỚC khi có số.

## 1. Bảng Stage 1 (CPU, không đọc test thêm lần nào)

Chấm lại lần đọc test DUY NHẤT của Bước 3 (2026-11-05, `~/reslat_step3_20261105/`): cùng ứng viên (OFF + R1, chuyên gia
L_lora 3 seed, R1 fit trên toàn bộ val PL, cutpoint PL fit trên val), cùng lệnh, thêm `residual_stack.py --save-arms`,
rồi `scripts/r1_stage1_table.py`. Không chọn gì.

- **G1:** JSON chạy lại phải trùng `step3_test.json` từng byte (cờ mới chỉ thêm file).
- **Báo cáo:** weighted P/R/F1, F1-5, macro recall, AUROC N/P/U và trung bình, OFF và OFF + R1, hiệu có CI (bootstrap
  cặp 2.000, seed 16), toàn test và nhóm PL; headline = cutpoint (không phải giao thức bài báo), argmax ghi bên cạnh.
- OFF ở đây dùng cutpoint PL của chính nó (cùng quy trình với R1); OFF theo file cutpoint gốc ghi riêng (`off_reported`).

## 2. Stage 2 đầy đủ trên OFF + R1 (GPU ~2 ngày)

Công thức = P2 đã báo cáo (`meta_cxr_qformer_with_mhcac_prompt`, `--prompt-style paper_context`, `--train-cues
oracle_mix` 0,2, `--lora-lr 3e-4`, 2 epoch, batch 2 × 8, seed 16, chọn epoch theo val loss), chỉ đổi Stage 1:

- Stage 1 = `run_20261024_nomv` phase1c best với `--stage1-options model.multi_view=false model.loss.lambda_mpc=0.0
  model.loss.lambda_view_consistency=0.0`, cue `--cue-rule cutpoints --threshold-path configs/stage1_cutpoints/run_20261024_nomv.json`.
  File này = `~/nomv_probe_20261024/cutpoints_nomv.json` (thư mục đã mất trên host): fit lại 2026-11-27 bằng
  `calibrate_thresholds.py --rule cutpoints` trên npz val của OFF, trùng `off_cut` trong `r1_val.npz` của bước B từng bit.
- Cue của study PL = R1: `--cue-override-train/val` = công thức của bước B (`~/r1s2b_20261108/r1_{train,val}.npz`),
  test = `r1_stage2_cues.py --test-only --recipe r1_val.npz` (A, B, cutpoint chép từng bit; chuyên gia L test của Bước 3).
- Manifest v3 (`env_config` của `~/Meta-CXR-v3`) như P2; checkout mới của nhánh ở commit ghi trong log.
- Sinh test: beam 4 / lp 2 (số chính) và greedy, `--limit 0`, `--max-new-tokens 256`.

**Kiểm (dừng nếu sai):** GPU rảnh và không job nào chạy; Stage-1 load `unexpected=0`; log có "train R1 override" và
"val R1 override"; test có "[cues] override"; adapter có `adapter_model.safetensors` + `img_proj.pt`;
`n_failed == 0`.

**Quy tắc đọc (chốt trước):** đây là số chính của pipeline, không phải lựa chọn giữa các ứng viên, nên không có luật
"qua/không qua". Báo cáo: giao thức bài báo (BLEU-1/4, METEOR, ROUGE-L, CIDEr, BERTScore distilroberta rescale) và
CheXbert micro/macro F1-14, F1-5, trên toàn test. So với P2 đã báo cáo (Stage 1 = `run_20261005_paper`, fusion ON) chỉ
MÔ TẢ, ghép cặp theo `sample_key` (bootstrap 2.000): hai lượt khác Stage 1, cohort train oracle_mix và một seed mỗi
bên, nên một hiệu nằm trong NB Stage 2 (BERTScore 0,0054, CheXbert micro F1-14 0,0192) không được đọc là khác biệt.
Luôn ghi "không phải điều kiện của bài báo" (mô hình đọc indication + FINDINGS lần trước). Test đọc một lần.

## Execution report — phần 1, bảng Stage 1 (CPU 2026-11-27, `~/r1table_20261127/`)

Checkout `~/Meta-CXR-d029` + 3 file của `9367c52`. **G1:** `residual_stack` chạy lại trùng `step3_test.json` ở mọi con số
(chỉ thêm hai khoá `gate: none`, `rule_gate: null` của R1H, có sau 05/11): D1 +0,0222 [+0,0134, +0,0304], `whole_test`
wF1 OFF+L 0,8203 / OFF 0,8189. File cutpoint của OFF đã mất trên host; bản fit lại (`configs/stage1_cutpoints/
run_20261024_nomv.json`) trùng `off_cut` của bước B từng bit. Test n = 3.269, trong đó PL 1.196; R1 = TB 3 seed;
bootstrap cặp 2.000.

**Toàn test, headline (cutpoint fit trên val — không phải giao thức bài báo):**

| chỉ số | OFF | OFF + R1 | hiệu [CI 95%] |
|---|---|---|---|
| weighted precision | 0,8186 | 0,8157 | −0,0029 [−0,0041, −0,0005] |
| weighted recall | 0,8338 | 0,8367 | +0,0029 [+0,0020, +0,0038] |
| weighted F1 | 0,8189 | **0,8203** [0,8161, 0,8248] | +0,0015 [+0,0006, +0,0023] |
| F1-5 | 0,7496 | **0,7517** [0,7436, 0,7592] | +0,0021 [+0,0005, +0,0037] |
| macro recall | 0,4433 | 0,4423 | −0,0011 [−0,0031, +0,0009] |
| AUROC N / P / U (gộp, thô) | 0,7772 / 0,7861 / 0,6446 | 0,7687 / 0,7767 / 0,6656 | −0,0085* / −0,0093* / +0,0210 (CI qua 0) |
| AUROC TB | 0,7382 | 0,7387 | +0,0006 [−0,0096, +0,0094] |

**Toàn test, argmax (giao thức bài báo):** OFF wP/wR/wF1 0,8463 / 0,7805 / 0,7738, F1-5 0,6558; OFF + R1 0,8375 / 0,8007 /
0,7928, F1-5 0,6923 (wF1 +0,0190 [+0,0171, +0,0209], F1-5 +0,0365 [+0,0328, +0,0405], macro recall −0,0006 CI qua 0).

**Nhóm PL (n = 1.196), headline:** wF1 0,8476 → 0,8522 (+0,0046 [+0,0024, +0,0069]), F1-5 0,8080 → 0,8139 (+0,0059
[+0,0017, +0,0102]), AUROC P 0,8009 → 0,8079 (+0,0070*), U +0,0473*, TB +0,0211*; argmax wF1 +0,0387*, F1-5 +0,0720*,
macro recall −0,0166*.

**Đọc:** trên toàn test OFF + R1 hơn OFF một chút ở wF1 / F1-5 (CI loại 0, nhưng hiệu nhỏ: +0,0015 / +0,0021), đổi
precision lấy recall. AUROC gộp thô giảm vì lệch thang PL / non-PL (đã biết; hiệu chỉnh theo nhóm cho +0,0060
[+0,0040, +0,0079], xem PLAN-2026-11-04 "Hiệu chỉnh theo nhóm trên TEST"). Dưới argmax hiệu lớn hơn nhiều, chủ yếu ở PL —
là dịch điểm vận hành (R1 làm xác suất P/U lớn hơn), không phải bằng chứng xếp hạng tốt hơn. Kết luận của Bước 3 giữ
nguyên: PARTIAL, "lợi ích chủ yếu do ghép thêm một mô hình". `off_reported` (file cutpoint trên mọi study, như số đã báo
cáo của OFF): wF1 0,8174, F1-5 0,7484, macro recall 0,4403.

### Bảng argmax (giao thức bài báo), test n = 3.269 — theo yêu cầu của user 2026-11-27

ON = `run_20261005_paper` (fusion ON, chấm lại `~/argmax_on_20261127/`, bootstrap 1.000; trùng số đã ghi). OFF và
OFF + R1 từ `~/r1table_20261127/table_test.json` (bootstrap 2.000). AUROC không phụ thuộc luật quyết định.

| | Bài báo | ON | OFF | OFF + R1 |
|---|---|---|---|---|
| weighted P | 0,87 | 0,8392 | 0,8463 | 0,8375 |
| weighted R | 0,78 | 0,7814 | 0,7805 | 0,8007 |
| weighted F1 | 0,73 | 0,7795 | 0,7738 | 0,7928 |
| F1-5 | 0,701 | 0,6687 | 0,6558 | 0,6923 |
| macro recall | — | 0,4609 | 0,4548 | 0,4543 |
| AUROC N / P / U | — | 0,7780 / 0,7836 / 0,6633 | 0,7772 / 0,7861 / 0,6446 | 0,7687 / 0,7767 / 0,6656 |

OFF + R1 − OFF (cặp): wP −0,0088*, wR +0,0202*, wF1 +0,0190 [+0,0171, +0,0209], F1-5 +0,0365 [+0,0328, +0,0405], macro
recall −0,0006 (CI qua 0). ON − OFF+R1 chưa bootstrap cặp.

## Execution report — phần 2, Stage 2 đầy đủ trên OFF + R1 (GPU 2026-11-27 17:38 → 2026-11-30 00:05, `~/s2main_20261127/`)

Checkout `~/Meta-CXR-s2main` ở `9367c52`, manifest v3. **Mọi kiểm đều qua:** Stage-1 load `missing=758 unexpected=0`;
"train R1 override" (91.528 study PL, đổi cue 20.091 study / 25.440 ô, khớp OFF 1,0), "val R1 override" (714 PL, đổi 170 /
220), test "[cues] override" (1.088 PL, đổi 450 / 609; cả beam và greedy); adapter có `adapter_model.safetensors` +
`img_proj.pt`; `n_failed 0` ở cả hai lượt sinh (2.800 / 2.800); log kết thúc `S2MAIN_ALL_DONE`.

Train: epoch 1 train 1,01238 / val 0,98335; **epoch 2 train 0,84234 / val 0,94892 (giữ epoch 2)**; train 49h25m (17:38 → 19:04 ngày 29), sinh beam 2h58m, greedy 1h51m. (P2: val 0,95619,
Stage 1 khác nên không so được trực tiếp.)

**Test n = 2.800, giao thức bài báo (không phải điều kiện của bài báo: mô hình đọc indication + FINDINGS lần trước):**

| | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | BERTScore | CheXbert micro F1-14 | macro F1-14 | micro F1-5 | macro F1-5 |
|---|---|---|---|---|---|---|---|---|---|---|
| **OFF + R1, beam 4 / lp 2 (số chính)** | 0,442 | 0,196 | 0,194 | 0,358 | 0,437 | 0,471 | 0,5645 | 0,4268 | 0,6069 | 0,5359 |
| OFF + R1, greedy | 0,380 | 0,171 | 0,180 | 0,355 | 0,366 | 0,476 | 0,5662 | 0,4297 | 0,6056 | 0,5392 |
| P2 (ON), beam — đã báo cáo | 0,434 | 0,190 | 0,190 | 0,355 | 0,416 | 0,466 | 0,5644 | 0,4253 | 0,6148 | 0,5509 |
| P2 (ON), greedy | 0,376 | 0,168 | 0,177 | 0,354 | 0,375 | 0,474 | 0,5631 | 0,4242 | 0,6087 | 0,5417 |
| Bài báo META-CXR | 0,390 | 0,102 | 0,173 | 0,280 | 0,291 | 0,426 | — | — | — | — |

Hàng P2 tái hiện đúng số đã báo cáo (0,434 / 0,190 / 0,190 / 0,355 / 0,416 / 0,466; CheXbert micro F1-14 0,564).
Độ dài trung vị: beam 48 từ (P2 47), greedy 39 (P2 39).

**OFF + R1 beam − P2 beam, ghép cặp theo `sample_key`, bootstrap 2.000 (chỉ MÔ TẢ):** BERTScore +0,0051 [+0,0015; +0,0088],
ROUGE-L +0,0033 [+0,0000; +0,0067], BLEU-4 +0,0044 [+0,0007; +0,0084], CIDEr +0,0210 [−0,0096; +0,0513], lexicon CE
−0,0041 (CI qua 0); CheXbert micro F1-14 +0,0001 [−0,0088; +0,0092], macro F1-14 +0,0014 (CI qua 0), micro F1-5 −0,0078
[−0,0191; +0,0036], macro F1-5 −0,0150 [−0,0299; −0,0003]. 146 / 2.800 báo cáo trùng từng chữ.

**Đọc (theo quy tắc chốt trước):** mọi hiệu nằm trong NB Stage 2 (BERTScore 0,0054, CheXbert micro F1-14 0,0192), kể cả
những hiệu có CI loại 0 — một seed mỗi bên, Stage 1 và cohort `oracle_mix` khác nhau, nên KHÔNG đọc là khác biệt. Kết
luận: Stage 2 trên Stage 1 của pipeline chính (OFF + R1) cho chất lượng báo cáo **ngang** P2 (ON); việc đổi Stage 1 sang
OFF + R1 không làm Stage 2 tệ đi và cũng không chứng minh được tốt hơn. F1-5 (CheXbert) hơi thấp hơn, macro F1-5 có CI
chạm biên 0, vẫn trong NB. Chỉ số tổng hợp ở `~/s2main_20261127/score/{paper_protocol,ce_chexbert}.json` trên máy train.
