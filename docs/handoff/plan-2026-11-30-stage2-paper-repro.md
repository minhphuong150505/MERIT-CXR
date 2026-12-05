# PLAN 2026-11-30 — Stage 2 theo cấu hình bài báo (tái hiện), Stage 1 = OFF

User duyệt 2026-11-30: (1) cue Eq. 22 như bài báo, Stage 1 = OFF (`run_20261024_nomv`), không R1; (2) 2 epoch như lượt
pipeline chính; (3) lượt MÔ TẢ, không có luật qua / không qua. Quy tắc đọc dưới đây chốt TRƯỚC khi có số.

## Cấu hình

| | giá trị | ghi chú |
|---|---|---|
| mode | `meta_cxr_qformer_with_mhcac_prompt` | LLM không nhận ảnh gốc; 32 soft token + danh sách P/N/U dạng chữ |
| prompt | `--prompt-style paper` | instruction của `inference.py` gốc, từng byte; KHÔNG indication, KHÔNG FINDINGS lần trước |
| cue | `--cue-rule paper_thresholds`, `configs/stage1_thresholds_eq22/run_20261024_nomv.json` | Eq. 22 fit trên val của OFF (1.808 study) bằng `calibrate_thresholds.py` (mặc định `roc_distance`), 2026-11-30 |
| cue lúc train | `--train-cues predicted` | cue của MHCAC, như lúc suy luận (bỏ `oracle_mix`, bài báo không có) |
| LoRA | r 8 / alpha 16 (mặc định của `paper`), `--lora-lr 1e-4` (mặc định) | |
| Stage 1 | OFF phase1c best, `--stage1-options model.multi_view=false model.loss.lambda_mpc=0.0 model.loss.lambda_view_consistency=0.0` | |
| huấn luyện | 2 epoch, batch 2 × 8, seed 16, chọn epoch theo val loss, recovery mỗi 32 update | như `~/s2main_20261127` |
| dữ liệu | manifest v3 (`env_config` của `~/Meta-CXR-v3`), `findings_only` | |
| sinh test | beam 4 / lp 2 và greedy, `--limit 0`, `--max-new-tokens 256` | đọc test MỘT lần |

Khác bài báo, ghi trong luận văn: LLM là MedGemma 1.5 4B QLoRA NF4 (không phải Vicuna-7B, D-027); Stage 1 là OFF của dự án.

## Chạy

`~/s2paper_chain.sh` (bản deploy trên host), output `~/s2paper_20261130/`, checkout mới `~/Meta-CXR-s2paper`, log
`~/s2paper_20261130.log`. Thứ tự: smoke (200 / 20 / 10) → train đầy đủ → sinh beam, greedy → chấm.

**Kiểm (dừng nếu sai):** GPU rảnh và không job nào chạy; file Eq. 22 tracked trùng bản fit trên host; manifest v3; adapter
có `adapter_model.safetensors` + `img_proj.pt`, `r` 8, `lora_alpha` 16, prompt style `paper`; Stage-1 load
`unexpected=0`; mỗi lượt sinh `n_written 2800`, `n_failed 0`; log kết thúc `S2PAPER_ALL_DONE`. Không resume giữa epoch.

## Quy tắc đọc (chốt trước)

Lượt mô tả. Báo cáo: giao thức bài báo (BLEU-1..4, METEOR, ROUGE-L, CIDEr, BERTScore distilroberta rescale) và CheXbert
micro / macro F1-14, F1-5 trên toàn test 2.800, đặt cạnh bài báo và cạnh pipeline chính (`~/s2main_20261127`, D-031), ghép
cặp theo `sample_key`, bootstrap 2.000. Hiệu nằm trong NB Stage 2 (BERTScore 0,0054, CheXbert micro F1-14 0,0192) không
đọc là khác biệt. Lượt này khác pipeline chính ở nhiều điểm cùng lúc (prompt, cue rule, cue lúc train, LoRA, lr, Stage 1
không R1), nên hiệu với pipeline chính KHÔNG quy được cho một thay đổi nào. Tham chiếu lịch sử: v3 (paper mode, Stage 1
ON, 1 epoch, beam) 0,357 / 0,098 / 0,137 / 0,265 / 0,128 / 0,369 — không ghép cặp được (khác khoá).

## Execution report (GPU 2026-11-30 00:35 → 2026-12-01 18:04, `~/s2paper_20261130/`)

Checkout `~/Meta-CXR-s2paper` ở `2caa0b7`. **Mọi kiểm đều qua:** file Eq. 22 tracked trùng bản fit trên host; manifest
v3; smoke 00:36 → 00:40; adapter r 8 / alpha 16 / prompt `paper` (smoke và full); Stage-1 load `unexpected=0`; mỗi lượt sinh
`n_written 2800`, `n_failed 0`; log kết thúc `S2PAPER_ALL_DONE`.

Train ~18h mỗi epoch (~1,35 it/s, nhanh hơn P2): epoch 1 train 1,07458 / val 1,04485; **epoch 2 train 0,93272 / val
1,03259 (giữ epoch 2)**; xong 2026-12-01 13:42. Sinh beam 2h36m, greedy 1h34m.

**Test n = 2.800, giao thức bài báo:**

| | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | BERTScore | CheXbert micro F1-14 | macro F1-14 | micro F1-5 | macro F1-5 |
|---|---|---|---|---|---|---|---|---|---|---|
| **Cấu hình bài báo, beam 4 / lp 2** | 0,363 | 0,100 | 0,143 | 0,268 | 0,160 | 0,371 | 0,4931 | 0,3176 | 0,5429 | 0,4752 |
| Cấu hình bài báo, greedy | 0,228 | 0,061 | 0,110 | 0,237 | 0,101 | 0,322 | 0,3950 | 0,2760 | 0,4553 | 0,3909 |
| Pipeline chính (D-031), beam | 0,442 | 0,196 | 0,194 | 0,358 | 0,437 | 0,471 | 0,5645 | 0,4268 | 0,6069 | 0,5359 |
| Bài báo META-CXR | 0,390 | 0,102 | 0,173 | 0,280 | 0,291 | 0,426 | — | 0,428 (CE) | — | — |
| v3 (paper mode, Stage 1 ON, 1 epoch, 10/2026), beam | 0,357 | 0,098 | 0,137 | 0,265 | 0,128 | 0,369 | — | — | — | — |

Độ dài trung vị: beam 48 từ, greedy 29 (pipeline chính 48 / 39).

**Cấu hình bài báo beam − pipeline chính beam (ghép cặp, bootstrap 2.000):** BERTScore −0,0997 [−0,1053; −0,0940], ROUGE-L
−0,0903, CIDEr −0,2771, BLEU-4 −0,0972, lexicon CE −0,0920; CheXbert micro F1-14 −0,0714 [−0,0824; −0,0593], macro F1-14
−0,1092, micro F1-5 −0,0641, macro F1-5 −0,0607. Mọi CI loại 0 và mọi hiệu lớn hơn NB Stage 2 nhiều lần.

**Đọc (theo quy tắc chốt trước, lượt mô tả):**
- So với bài báo: BLEU-1 / BLEU-4 / ROUGE-L sát số bài báo (−0,027 / −0,002 / −0,012); METEOR −0,030, CIDEr −0,131,
  BERTScore −0,055 thấp hơn; CheXbert macro F1-14 0,318 so với CE 0,428 của bài báo (bài báo không nói rõ labeler, nên chỉ
  tham khảo). Kết quả gần v3 (cùng prompt, Stage 1 khác, 1 epoch), nên 2 epoch và Stage 1 OFF không đổi bức tranh.
- So với pipeline chính: kém rõ trên mọi chỉ số. Lượt này khác pipeline chính ở nhiều điểm cùng lúc (không indication /
  FINDINGS lần trước, cue Eq. 22, cue lúc train từ MHCAC, LoRA r8, lr 1e-4, không R1), nên hiệu KHÔNG quy được cho một thay
  đổi nào.
- Đây là số "tái hiện cấu hình bài báo" (LLM vẫn là MedGemma 4B, D-027), không thay số báo cáo D-031.
Chỉ số tổng hợp: `~/s2paper_20261130/score/{paper_protocol,ce_chexbert}.json` trên máy train.
