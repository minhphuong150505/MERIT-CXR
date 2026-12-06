# Tổng hợp Kết quả Thực nghiệm MERIT-CXR (Bản tiếng Việt cho Luận văn, 2026-12-06)

Tài liệu này tổng hợp các bảng số liệu và chú thích tiếng Việt tương ứng với bộ hình/bảng trong `eval/thesis_results_20261206/results/`, sử dụng đúng quy ước đánh giá của dự án **MERIT-CXR** (3 lớp `Âm tính / Dương tính / Không chắc chắn`, chấm Stage 1 bằng `argmax`, bootstrap ghép cặp 95% theo nghiên cứu). Không chứa dữ liệu bệnh nhân, ID hay văn bản báo cáo gốc.

---

## 1. Thuật toán 1 — Quy trình suy luận của MERIT-CXR

File gốc: `algorithm1_merit_cxr.{png,pdf,tex,md}`.

So với Algorithm 1 của bài báo META-CXR gốc (chỉ nhận ảnh thẳng và không có ngữ cảnh), quy trình suy luận của **MERIT-CXR** bổ sung:
1. **Đầu vào đa góc chụp và ngữ cảnh**: Ảnh X-quang ngực thẳng (`PA`/`AP`), ảnh nghiêng tùy chọn (`LATERAL`/`LL` với nhóm nghiên cứu `PL`), chỉ định lâm sàng (*Clinical Indication*) và phần `FINDINGS` của lần chụp gần nhất trước đó.
2. **Nhánh chuyên gia ảnh nghiêng R1 (`MedCLIP-Swin + LoRA`, 3 hạt giống × 2 fold)**: chỉ kích hoạt khi nghiên cứu có đủ ảnh thẳng + ảnh nghiêng (`PL`), ghép ở mức log-xác suất đầu ra:
   $$z_f = \log p_f^{\text{OFF}} + a_f \log p_f^{\text{lateral}} + b_f \quad (0 \le a_f \le 3)$$
   Các nghiên cứu không có ảnh nghiêng giữ nguyên kết quả **trùng từng bit** với `OFF`.
3. **Tách bạch hai điểm vận hành**: đánh giá Stage 1 bằng **`argmax`** theo đúng giao thức bài báo, còn danh sách gợi ý bệnh (`P/N/U`) đưa sang Stage 2 dùng **hai ngưỡng cắt (`cutpoints`)** ước lượng trên tập thẩm định (`val`).
4. **Stage 2**: `MedGemma 1.5 4B` (4-bit NF4 + QLoRA `r=8, alpha=16`), giải mã tìm kiếm chùm (`beam = 4`, `length_penalty = 2.0`, tối đa 256 token).

---

## 2. Bảng 1 — Thống kê dữ liệu đa góc chụp và phân bố nhãn CheXpert

File gốc: `table1_dataset_views.{md,csv,tex}`, `table1_label_distribution.{md,csv,tex}`, `table1_view_and_label_distribution.{png,pdf}`.

### Bảng 1a: Phân chia dữ liệu MIMIC-CXR-JPG theo góc chụp và mức nghiên cứu

| Tập dữ liệu | Tổng ảnh | Ảnh thẳng (`PA+AP`) | Ảnh nghiêng (`LAT+LL`) | Góc khác | Tổng nghiên cứu | Có nhãn CheXpert | Nhóm `PL` (Thẳng + Nghiêng) | Chỉ ảnh thẳng | Stage 2 `FINDINGS` hợp lệ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Huấn luyện (`Train`) | 368.960 | 237.972 | 115.647 | 15.341 | 222.758 | 220.379 | 103.239 (46,3%) | 110.126 | 170.370 |
| Thẩm định (`Val`) | 2.991 | 1.959 | 908 | 124 | 1.808 | 1.786 | 800 (44,2%) | 933 | 1.360 |
| Kiểm tra (`Test`) | 5.159 | 3.403 | 1.431 | 325 | 3.269 | 3.248 | 1.199 (36,7%) | 1.842 | 2.800 |
| **Tổng cộng** | **377.110** | **243.334** | **117.986** | **15.790** | **227.835** | **225.413** | **105.238 (46,2%)** | **112.901** | **174.530** |

*Ghi chú: Theo chỉ mục `build_study_index` (`anchor_priority=[PA, AP, lateral]`, `max_aux_views=1`), số nghiên cứu thuộc nhóm `PL` lần lượt là `103.062` (Train), `797` (Val) và `1.196` (Test). Khác với Bảng 1 của bài báo META-CXR (đếm theo ảnh và có hiện tượng đổi cột N/U ở một số bệnh), đề tài huấn luyện và đánh giá nhất quán ở **mức nghiên cứu**, giữ toàn bộ góc chụp.*

---

## 3. Bảng 2 & Bảng 3 — Kết quả sinh báo cáo Stage 2 trên tập kiểm tra MIMIC-CXR (`n = 2.800`)

File gốc: `table2_nlp_metrics.{md,csv,tex}`, `table3_clinical_metrics.{md,csv,tex}`, `table2_3_stage2_comparison.{png,pdf}`.

### Bảng 2: Các chỉ số ngôn ngữ tự nhiên chuẩn (NLP Metrics)

| Phương pháp | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr |
|---|---:|---:|---:|---:|---:|---:|---:|
| META-CXR (Bài báo gốc) | 0,390 | 0,255 | 0,175 | 0,102 | 0,173 | 0,280 | 0,291 |
| MERIT-CXR `(A)` — Cấu hình đầu vào bài báo (`OFF`) | 0,363 | 0,218 | 0,143 | 0,100 | 0,143 | 0,268 | 0,160 |
| MERIT-CXR `(A+R1)` — Đầu vào bài báo + cue R1 | 0,371 | 0,224 | 0,147 | 0,104 | 0,145 | 0,269 | 0,146 |
| MERIT-CXR `(B)` — `OFF` + Ngữ cảnh lâm sàng & thời gian\* | 0,441 | 0,315 | 0,243 | 0,195 | 0,193 | 0,357 | 0,431 |
| **MERIT-CXR `(C)` — Đầy đủ (`OFF + R1 + Ngữ cảnh`)\*** | **0,442** | **0,316** | **0,243** | **0,196** | **0,194** | **0,358** | **0,437** |

### Bảng 3: Các chỉ số hiệu quả lâm sàng và ngữ nghĩa (BERTScore & CheXbert)

| Phương pháp | BERTScore | RadGraph F1 | RadCliQ (↓) | Macro P (14) | Macro R (14) | Macro F1 (14) | Micro F1 (14) | Macro F1 (5) | Micro F1 (5) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| META-CXR (Bài báo gốc) | 0,426 | 0,224 | 1,211 | 0,411 | 0,465 | 0,428 | — | — | — |
| MERIT-CXR `(A)` — Đầu vào bài báo | 0,371 | — | — | 0,379 | 0,312 | 0,318 | 0,493 | 0,475 | 0,543 |
| MERIT-CXR `(A+R1)` — Đầu vào bài báo + R1 | 0,375 | — | — | 0,381 | 0,316 | 0,324 | 0,499 | 0,480 | 0,548 |
| MERIT-CXR `(B)` — `OFF` + Ngữ cảnh\* | 0,469 | — | — | 0,532 | 0,394 | 0,427 | 0,556 | 0,536 | 0,599 |
| **MERIT-CXR `(C)` — Đầy đủ (`OFF + R1 + Ngữ cảnh`)\*** | **0,471** | — | — | **0,519** | **0,400** | **0,427** | **0,565** | **0,536** | **0,607** |

*\*Cảnh báo không tương đương điều kiện đầu vào: Các lượt `(B)` và `(C)` bổ sung chỉ định chụp và phần `FINDINGS` của lần chụp trước, trong khi bài báo META-CXR không dùng. Đóng góp rõ rệt đến từ gói thay đổi Stage 2 (`B − A`: BERTScore `+0,0978`, CheXbert Micro F1-14 `+0,0631`, vượt xa ngưỡng nhiễu hạt giống NB `0,0054 / 0,0192`); tác động riêng của R1 sang Stage 2 (`C − B` và `A+R1 − A`) nằm trong vùng nhiễu một hạt giống.*

---

## 4. Hình 5 & Bảng A1 (Phụ lục) — Phân loại 14 bệnh ba lớp trên tập kiểm tra (`n = 3.269`, `argmax`)

File gốc: `figure5_auroc_curves_off_r1.{png,pdf}`, `figure5_auroc_curves_off.{png,pdf}`, `table_a1_per_observation.{md,csv,tex}`, `figure_a1_r1_per_finding_delta.{png,pdf}`.

| Bất thường (Observation) | Test P / U (n) | AUROC-P `OFF` | AUROC-P `OFF+R1` | Weighted F1 `OFF` | Weighted F1 `OFF+R1` | Δ AP-P trên `PL` [KTC 95%] |
|---|---:|---:|---:|---:|---:|---:|
| **Atelectasis** | 731 / 191 | 0,7658 | 0,7657 | 0,6359 | 0,6592 | +0,0243 [+0,0045; +0,0396] |
| **Cardiomegaly** | 866 / 115 | 0,7574 | 0,7649 | 0,4077 | 0,5409 | +0,0402 [+0,0143; +0,0657] |
| **Consolidation** | 220 / 97 | 0,7642 | 0,7365 | 0,8228 | 0,8306 | +0,0049 [−0,0130; +0,0268] |
| **Edema** | 683 / 289 | 0,8446 | 0,8443 | 0,6824 | 0,6890 | +0,0174 [−0,0005; +0,0351] |
| **Pleural Effusion** | 1.074 / 130 | 0,8888 | 0,8903 | 0,7302 | 0,7418 | +0,0241 [+0,0157; +0,0335] |
| Enlarged Cardiomediastinum | 151 / 204 | 0,6606 | 0,6841 | 0,8414 | 0,8417 | +0,0034 [−0,0051; +0,0207] |
| Fracture | 89 / 4 | 0,6854 | 0,6179 | 0,9573 | 0,9573 | +0,0037 [−0,0163; +0,0336] |
| Lung Lesion | 123 / 18 | 0,7393 | 0,7217 | 0,9310 | 0,9339 | −0,0125 [−0,0351; +0,0038] |
| Lung Opacity | 1.038 / 79 | 0,7234 | 0,7248 | 0,6287 | 0,6520 | +0,0267 [+0,0120; +0,0409] |
| No Finding | 568 / 0 | 0,8201 | 0,8203 | 0,8226 | 0,8345 | +0,0000 [+0,0000; +0,0000] |
| Pleural Other | 63 / 16 | 0,8485 | 0,8180 | 0,9624 | 0,9638 | −0,0013 [−0,0190; +0,0117] |
| Pneumonia | 335 / 350 | 0,7353 | 0,7036 | 0,6973 | 0,7068 | +0,0172 [−0,0010; +0,0405] |
| Pneumothorax | 112 / 19 | 0,8676 | 0,8765 | 0,9299 | 0,9390 | −0,0079 [−0,1220; +0,0724] |
| Support Devices | 1.125 / 4 | 0,9038 | 0,9055 | 0,7842 | 0,8090 | +0,0031 [−0,0143; +0,0208] |
| **Trung bình 5 bệnh chính (F1-5)** | — | **0,8042** | **0,8003** | **0,6558** | **0,6923** | **+0,0222** |
| **Trung bình toàn bộ 14 bệnh** | — | **0,7861** | **0,7767** | **0,7738** | **0,7928** | **+0,0102** |

---

## 5. Hình 6 — So sánh định tính sinh báo cáo và Bản đồ chú ý chồng lớp (MHCAC)

File cục bộ (không commit lên Git công khai theo DUA PhysioNet): `figure6_qualitative_comparison.png`.

- **Chú thích hình đề xuất cho luận văn**: *Hình 6. So sánh định tính báo cáo sinh ra trên các nghiên cứu kiểm tra MIMIC-CXR có đủ ảnh thẳng và ảnh nghiêng (`PL`). Cột 1 hiển thị ảnh thẳng (`PA`/`AP`) kèm ảnh nghiêng phụ (`LL`/`LATERAL`); Cột 2 là nhãn và báo cáo `FINDINGS` đối chiếu của bác sĩ; Cột 3 là cấu hình đầu vào bài báo `(A)`; Cột 4 là hệ thống MERIT-CXR đầy đủ `(C: OFF + R1 + Ngữ cảnh)`; Cột 5 là bản đồ chú ý đa luồng của khối MHCAC phủ lên ảnh thẳng.*
