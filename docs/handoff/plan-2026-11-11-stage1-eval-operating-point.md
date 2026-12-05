# Đánh giá Stage 1: tách "mô hình tốt hơn" khỏi "điểm cắt tốt hơn"

Báo cáo đầu vào cho một agent nghiên cứu. Viết 2026-11-11, branch `feat/stage2-finding-tokens`, commit `6aa1c84`.
Mục tiêu: đề xuất cách đánh giá Stage 1 để một so sánh giữa hai mô hình (ON với OFF, OFF + R1 với OFF, ...) không còn
phụ thuộc vào quy tắc quyết định đang dùng. **Agent nghiên cứu chỉ đề xuất; mọi lượt chạy mới, nhất là mọi lần đọc test,
cần người dùng duyệt trước** (xem mục 6).

## 1. Vấn đề, một câu

Cùng một cặp mô hình, kết luận đổi theo quy tắc quyết định: dưới **argmax** (giao thức bài báo) chênh lệch F1 lớn và có
ý nghĩa; dưới **hai cutpoint fit trên val** (quy tắc headline của đề tài) chênh lệch gần như biến mất. Hiện chưa có công
cụ nào nói được phần nào của chênh lệch argmax là khả năng xếp hạng/thông tin thật, phần nào chỉ là dịch điểm cắt hay
hiệu chỉnh xác suất.

## 2. Bối cảnh cần biết

- **Ba lớp, không bao giờ nhị phân** (D-023, `CLAUDE.md` mục "Three classes, never binary"): mỗi finding là
  Negative (0) / Positive (1) / Uncertain (2), khi train và khi chấm. Đừng đề xuất chuyển sang "present / absent" như một
  cách chấm headline. Các chỉ số "present" (P hoặc U so với N, trên `s = p_pos/(p_pos+p_neg)`) đã được dùng làm chỉ số
  xếp hạng mô tả, ví dụ AP present; vẫn quyết định ba lớp.
- **Giao thức bài báo** (`training/evaluation/classification_metrics.py`, `evaluate_classification`): argmax ba lớp;
  precision / recall / F1 có trọng số kiểu sklearn theo từng finding (`zero_division=1`), lấy trung bình 14 finding
  (bài báo Fig. 10: 0,87 / 0,78 / 0,73); `mean_weighted_f1_5` trên Atelectasis, Cardiomegaly, Consolidation, Edema,
  Pleural Effusion (Bảng 5/7: 0,701); AUROC one-vs-rest theo lớp. Số của bài báo tự mâu thuẫn (P 0,87, R 0,78 mà F1
  0,73) và bài báo không công bố dự đoán, nên không kiểm tra lại được.
- **Quy tắc headline của đề tài** (từ 2026-10-10): hai cutpoint mỗi finding trên `s`, N < t1 <= U < t2 <= P, fit trên
  val để cực đại wF1 của finding đó (`threshold_calibration.fit_severity_cutpoints`, lưới 121). Không phải giao thức
  bài báo.
- **Thanh nhiễu seed (NB)** đã được người dùng chấp nhận (2026-10-26): một kết luận chỉ được đưa ra khi CI của quy tắc
  khai báo trước qua VÀ chênh lệch lớn hơn NB ở ngân sách đó. Bootstrap theo study chỉ phủ nhiễu lấy mẫu, không phủ
  nhiễu seed.
- **Tập:** val n = 1.808, test n = 3.269 (bootstrap 1.000 đến 2.000 lần, theo study). Nhóm PL = study có cả frontal
  và lateral (test 1.196, val 797).

## 3. Các mô hình được nói tới

| Tên | Là gì | Nguồn dự đoán (trên host) |
|---|---|---|
| ON | `run_20261005_paper`, View Fusion bật, mô hình Stage 1 đang báo cáo | `~/run_20261005_paper/...` (npz val/test của eval hook) |
| OFF | `run_20261024_nomv`, cùng công thức, không fusion / adapter / MPC | `~/run_20261024_nomv/phase1c/mimic_cxr_full_blip2/result/{val,test}_predictions_epoch_best.npz` |
| OFF + R1 | OFF giữ nguyên; trên study PL cộng log-prob của chuyên gia lateral (Swin + LoRA, 3 seed) ở đầu ra: `z = log p_OFF + a[f]·log p_L + b[f]`, `a ∈ [0, 3]`, `b[f, neg] = 0`, L2 λ = 0,01, fit trên toàn bộ 797 val PL; ngoài PL giữ OFF từng bit | `scripts/residual_stack.py`; chuyên gia test `~/reslat_step3_20261105/pred/L_lora_s{16,17,18}_test.npz`, val `~/reslat_b1_20261105/folds/L_lora_s*_f{0,1}of2.npz` |

Cutpoint của OFF: `~/nomv_probe_20261024/cutpoints_nomv.json`. Cutpoint của ON:
`configs/stage1_cutpoints/run_20261005_paper.json`.

## 4. Bằng chứng

### 4.1 OFF + R1 trừ OFF, toàn test (n = 3.269), trung bình 3 seed

Lần đọc test chính thức (2026-11-05, cutpoint) và lần chấm lại bằng argmax (2026-11-11, **post hoc**, người dùng
duyệt; cùng xác suất, tái lập số cutpoint của 2026-11-05 đến từng chữ số).

| Chỉ số | OFF argmax | OFF+R1 argmax | Δ argmax [CI 95%] | OFF cutpoint | OFF+R1 cutpoint | Δ cutpoint |
|---|---|---|---|---|---|---|
| Precision có trọng số | 0,846 | 0,838 | −0,009 [−0,011; −0,005] | 0,819 | 0,816 | −0,003 |
| Recall có trọng số | 0,780 | 0,801 | +0,020 [+0,018; +0,022] | 0,834 | 0,837 | +0,003 |
| F1 có trọng số | 0,774 | 0,793 | +0,019 [+0,017; +0,021] | 0,8189 | 0,8203 | +0,0014 |
| F1 5 bệnh | 0,656 | 0,692 | +0,037 [+0,033; +0,040] | 0,7496 | 0,7517 | +0,0021 |
| Macro recall | 0,455 | 0,454 | −0,001 [−0,003; +0,002] | 0,4433 | 0,4423 | −0,0010 |
| AUROC trung bình (3 lớp × 14) | 0,7382 | 0,7387 | – | (không phụ thuộc quy tắc) | | |

Riêng nhóm PL (n = 1.196), argmax: wF1 0,812 → 0,851 (+0,039 [+0,034; +0,043]), F1-5 0,743 → 0,815 (+0,072
[+0,064; +0,080]), recall có trọng số +0,055, precision có trọng số −0,007, **macro recall −0,017 [−0,024; −0,009]**.
Cutpoint trên PL: wF1 0,8476 → 0,8522, F1-5 0,8080 → 0,8139.

Chỉ số xếp hạng (2026-11-05, không phụ thuộc quy tắc): trên PL, AP_pos(5 bệnh) 0,4824 → 0,5046, +0,0222
[+0,0134; +0,0304]; AUROC Pos +0,0070 [+0,0029; +0,0110]. Trên toàn test, AUROC Pos **gộp** 0,7861 → 0,7767
(−0,0094), vì thang điểm PL và non-PL lệch nhau. Hiệu chỉnh Platt theo nhóm (PL / non-PL, fit trên train) đưa về
R1_cal − OFF +0,0060 [+0,0040; +0,0079], trong đó OFF_cal − OFF +0,0033 là phần hiệu chỉnh của chính OFF.

### 4.2 ON trừ OFF, test, cùng hiện tượng

`docs/handoff/plan-2026-10-24-multi-view-ablation.md`. Argmax: F1-5 +0,0129 [+0,0090; +0,0174], wF1 +0,0057, macro
recall +0,0060 (đều có ý nghĩa). Dưới cutpoint riêng của từng arm: hòa (F1-5 0,749 so với 0,748). Bước 0
(`plan-2026-10-25-multi-view-step0.md`): trên 1.247 study hai ảnh, cùng checkpoint ON, có ảnh aux trừ không có ảnh aux:
argmax F1-5 −0,0116 [−0,0176; −0,0051] (ảnh aux có hại), nhưng dưới cutpoint riêng của từng arm wF1 +0,0053
[+0,0014; +0,0090] (ảnh aux có ích); AUROC trung bình −0,0005 (phẳng). Dấu của kết luận đổi theo quy tắc.

### 4.3 Cùng một checkpoint, đổi quy tắc

ON, test: argmax F1-5 0,669, cutpoint 0,749 (+0,081 [+0,074; +0,087]), AUROC không đổi
(`docs/results/paper_comparison.md` mục 4.1). Logit adjustment / dịch logit từng finding không đổi một quyết định nào dưới
cutpoint (đơn điệu trên `s`, `plan-2026-10-29-stage1-recall-input-audit.md`). Argmax gần như không bao giờ chọn
Uncertain.

## 5. Cách đọc hiện tại (giả thuyết, chưa đo)

R1 có một hệ số chặn `b[f]` cho từng finding, fit bằng cross-entropy trên val PL. Hệ số này một mình đã là một phép
hiệu chỉnh lại xác suất của OFF trên PL, nên argmax sau R1 chọn điểm cắt tốt hơn, giống việc cutpoint làm. Dấu hiệu
khớp giả thuyết: recall tăng, precision giảm, macro recall không tăng (trên PL giảm), và dưới cutpoint (đã tự chọn điểm
cắt cho từng arm) mức tăng gần như biến mất. **Đối chứng quyết định chưa chạy:** "OFF + chỉ bias" (`a = 0`, chỉ fit
`b`). Nếu argmax của nó lấy gần hết +0,037 F1-5, thì mức tăng argmax của R1 là hiệu chỉnh, không phải ảnh lateral.

Hệ quả cho cả đề tài: một chênh lệch F1 argmax giữa hai mô hình có thể đến từ việc mô hình này tình cờ được hiệu chỉnh
gần điểm cắt argmax hơn mô hình kia (ví dụ do trọng số lớp, số epoch, bias của head), không phải từ thông tin thêm.

## 6. Câu hỏi cho agent nghiên cứu

1. **Thiết kế bộ chấm tách ba thành phần**: (a) khả năng xếp hạng (AUROC/AP theo lớp, theo finding, không gộp qua
   nhóm); (b) hiệu chỉnh (log loss, Brier ba lớp, phân rã Brier của Murphy thành reliability / resolution /
   uncertainty, ECE theo lớp); (c) quyết định ở điểm cắt (argmax, cutpoint fit trên val cho từng arm). Đề xuất báo cáo
   nào là headline cho một claim "mô hình A tốt hơn B" và cách viết để không bị đọc nhầm.
2. **Đối chứng chống "chỉ là hiệu chỉnh"**: với mỗi so sánh, arm nào cần thêm. Ví dụ: hiệu chỉnh sau huấn luyện cho cả
   hai arm (temperature / vector scaling / Dirichlet calibration, fit trên val) rồi mới so argmax; arm "chỉ bias" cho
   các phương pháp xếp chồng. Kiểm tra trong tài liệu (Guo et al. 2017; Kull et al. 2019, Dirichlet calibration;
   Murphy 1973; các bài về proper scoring rule) cách làm chuẩn cho đa lớp, đa nhãn.
3. **So sánh tại điểm vận hành cố định**: ví dụ so recall của hai arm tại cùng precision fit trên val, hoặc so đường
   cong precision–recall ba lớp. Cái nào đúng tinh thần ba lớp (D-023) và không ngầm biến bài toán thành nhị phân?
4. **Chỉ số gộp qua nhóm** (PL và non-PL, hay qua finding): khi nào một AUROC gộp hợp lệ, và hiệu chỉnh theo nhóm có
   nên là bước bắt buộc trước khi gộp không.
5. **Giao thức bài báo**: bài báo dùng argmax nhưng không công bố gì về hiệu chỉnh. Nên báo cáo bên cạnh số bài báo thế
   nào để so sánh công bằng (ví dụ: argmax thô, argmax sau temperature scaling fit trên val, cutpoint).
6. **Nhiễu**: kết hợp NB (seed) với bootstrap (mẫu) cho các chỉ số mới; số seed tối thiểu.

Đầu ra mong muốn: một đề xuất ngắn (chỉ số, đối chứng, quy tắc đọc khai báo trước), kèm thứ tự ưu tiên và chi phí
(CPU hay GPU). Ưu tiên các bước làm được **trên val, chỉ CPU, từ các npz đã có**.

## 7. Ràng buộc

- Chọn trên val; test chỉ đọc theo quy tắc khai báo trước, sau khi người dùng duyệt. Lần chấm argmax ở mục 4.1 đã là
  một lần đọc test post hoc, nên mọi đề xuất phải kiểm chứng trên val trước.
- Mọi thay đổi hướng tới mục tiêu multi-view (ON thắng OFF) phải được người dùng xác nhận bằng tiếng Việt trước khi
  làm (`.claude/skills/multi-view-novelty/SKILL.md`).
- Không đổi quy tắc headline, YAML, hay code chấm mặc định khi chưa được duyệt. Code mới nên là opt-in, mặc định
  bit-identical.
- Không dữ liệu bệnh nhân trong báo cáo, commit hay `struct/` (không id, không đường dẫn ảnh, không văn bản báo cáo).
- Trap đã biết: `sample_keys` của prediction là cục bộ theo split (train và val có thể trùng key); npz của eval hook ghi
  "không nhãn" là −1, feature probe ghi −100; `fit_severity_cutpoints` coi −1 là thiếu.

## 8. Tài nguyên

- Code chấm: `training/evaluation/classification_metrics.py`, `training/evaluation/threshold_calibration.py`,
  `scripts/evaluate_stage1.py`, `scripts/compare_stage1_predictions.py`, `scripts/compare_stage1_operating_points.py`,
  `scripts/residual_stack.py`, `scripts/residual_pooled_calibration.py`.
- Hồ sơ: `docs/handoff/plan-2026-11-04-residual-lateral.md` (R1, Bước 3, hiệu chỉnh theo nhóm),
  `plan-2026-11-01-recall-operating-point.md`, `plan-2026-10-24-multi-view-ablation.md`,
  `plan-2026-10-25-multi-view-step0.md`, `docs/results/paper_comparison.md`.
- Lần chấm argmax post hoc: script và kết quả trên host `~/argmax_r1_20261111/` (`argmax_r1.py`, `result.json` chỉ chứa
  số tổng hợp, `run.log`). Chạy CPU dưới 10 phút với 1.000 lần bootstrap.

## Execution report — 2026-11-11, minhphuong (chấm argmax post hoc của ứng viên Bước 3)

- commit: `6aa1c84`; lệnh: `CUDA_VISIBLE_DEVICES="" python ~/argmax_r1_20261111/argmax_r1.py ~/argmax_r1_20261111/result.json`
  từ `~/Meta-CXR`, exit 0.
- Guard: nhóm test PL 1.196 / F1 1.841 / other 232; nhãn chuyên gia khớp nhãn OFF; R1 fit trên 797 val PL; số cutpoint
  toàn test và PL tái lập `~/reslat_step3_20261105/step3_test.json`.
- Kết quả: bảng mục 4.1.
- Không làm: đối chứng "chỉ bias", hiệu chỉnh nhiệt độ, chấm trên val. Chưa cập nhật `CLAUDE.md` / `README.md`.
