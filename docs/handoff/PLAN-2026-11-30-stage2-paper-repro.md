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
