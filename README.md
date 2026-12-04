<div align="center">

# MERIT-CXR

**M**ulti-view **E**xpert-token **R**eporting with **I**ndication and **T**emporal context

**Phân loại bất thường và sinh báo cáo X-quang ngực bằng mô hình thị giác – ngôn ngữ**

*Nghiên cứu mở rộng từ bài báo [META-CXR](https://doi.org/10.1109/ACCESS.2025.3606961) (IEEE Access, 2025)*

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-2.9-EE4C2C?logo=pytorch&logoColor=white) ![LLM](https://img.shields.io/badge/LLM-MedGemma%201.5%204B-4285F4) ![Dataset](https://img.shields.io/badge/Dataset-MIMIC--CXR-2E7D32) ![GPU](https://img.shields.io/badge/GPU-1%20%C3%97%2016%20GB-76B900?logo=nvidia&logoColor=white)

[Giới thiệu](#1-giới-thiệu) · [Bài báo gốc](#2-quan-hệ-với-bài-báo-gốc-meta-cxr) · [Kiến trúc](#3-kiến-trúc) · [Kết quả](#6-kết-quả) · [Cài đặt](#7-cài-đặt) · [Cách chạy](#8-cách-chạy) · [Hạn chế](#10-hạn-chế)

</div>

> [!IMPORTANT]
> Đây là mã nguồn nghiên cứu, **không phải thiết bị y tế**. Không dùng kết quả của mô hình để chẩn đoán hay điều trị.

---

## 1. Giới thiệu

**MERIT** là viết tắt của *Multi-view Expert-token Reporting with Indication and Temporal context*. Trong tiếng Anh, *merit* nghĩa là "giá trị, công trạng". Tên gọi giữ lại dòng dõi META-CXR và nêu ba trụ mới của dự án:

| Thành phần tên | Ý nghĩa trong dự án | |
|---|---|:---:|
| **Multi-view** | Dùng thêm ảnh nghiêng bên cạnh ảnh thẳng, qua chuyên gia lateral R1 | Trụ mới |
| **Expert-token** | Expert token của bộ phân loại MHCAC | Kế thừa META-CXR |
| **Reporting** | Sinh phần FINDINGS của báo cáo X-quang | Kế thừa META-CXR |
| **Indication** | Đọc chỉ định chụp của ca hiện tại | Trụ mới |
| **Temporal context** | Đọc FINDINGS của lần chụp trước của cùng bệnh nhân | Trụ mới |

Với một ca chụp X-quang ngực, MERIT-CXR làm hai việc:

1. **Phân loại 14 bất thường** theo bộ nhãn CheXpert. Mỗi bất thường nhận một trong ba lớp: *Âm tính*, *Dương tính* hoặc *Không chắc chắn*.
2. **Viết phần FINDINGS của báo cáo X-quang** bằng tiếng Anh, dựa trên đặc trưng ảnh, kết quả phân loại và bối cảnh lâm sàng của bệnh nhân.

| | Đầu vào | Đầu ra |
|---|---|---|
| **Giai đoạn 1** – Phân loại | Ảnh X-quang của một ca chụp (ảnh thẳng, thêm ảnh nghiêng nếu có) | 14 bất thường × 3 lớp, và 32 token biểu diễn ảnh |
| **Giai đoạn 2** – Sinh báo cáo | 32 token ảnh, danh sách bất thường, chỉ định chụp, FINDINGS của lần chụp trước | Đoạn văn FINDINGS |

**Kết quả chính trên tập test MIMIC-CXR**

| Nhiệm vụ | Chỉ số | META-CXR (bài báo) | **MERIT-CXR** |
|---|---|:---:|:---:|
| Phân loại | F1 có trọng số, 14 bất thường | 0,730 | **0,793** |
| Phân loại | F1 trung bình, 5 bất thường | **0,701** | 0,692 |
| Sinh báo cáo | BLEU-4 | 0,102 | **0,196** |
| Sinh báo cáo | ROUGE-L | 0,280 | **0,358** |
| Sinh báo cáo | BERTScore | 0,426 | **0,471** |
| Hiệu quả lâm sàng | F1 macro, 14 bất thường | 0,428 | 0,427 |

> [!WARNING]
> **Phần sinh báo cáo không so sánh cùng điều kiện với bài báo.** MERIT-CXR đọc thêm chỉ định chụp và FINDINGS của lần chụp trước, còn META-CXR thì không. Khi chạy với cấu hình đầu vào của bài báo, kết quả của chúng tôi **thấp hơn** bài báo. Xem [mục 6.2](#62-giai-đoạn-2--sinh-báo-cáo).

---

## 2. Quan hệ với bài báo gốc META-CXR

Dự án **dựa trên META-CXR**, kế thừa ý tưởng, kiến trúc tổng thể và mã nguồn ban đầu của công trình này:

> D. Edirisinghe, W. Nimalsiri, M. Hennayake, D. Meedeniya, G. Lim,
> **"Chest X-Ray Report Generation Using Abnormality Guided Vision Language Model"**,
> *IEEE Access*, vol. 13, pp. 157651–157673, 2025.
> [Bài báo](https://doi.org/10.1109/ACCESS.2025.3606961) · [Mã nguồn gốc](https://github.com/DasithEdirisinghe/META-CXR)

MERIT-CXR là một nghiên cứu mở rộng độc lập, **không phải bản phát hành chính thức** của nhóm tác giả META-CXR.

**Phần kế thừa từ META-CXR**

- Ba bộ mã hóa ảnh: BioViL-T, PubMedCLIP và MedCLIP-Swin.
- **META-Former**: Q-Former khởi tạo từ BLIP-2, nén ảnh thành 32 token.
- **MHCAC** (Multi-Head Cross-Attention Classifier): 8 expert token chung và 14 expert token riêng cho từng bất thường.
- Lịch huấn luyện ba pha, bài toán ba lớp và giao thức đánh giá.
- Cách đưa danh sách bất thường vào lời nhắc để dẫn hướng mô hình ngôn ngữ.

**Phần thay đổi và bổ sung của MERIT-CXR**

| Hạng mục | META-CXR | MERIT-CXR |
|---|---|---|
| Mô hình ngôn ngữ | Vicuna-7B, 8-bit | MedGemma 1.5 4B, 4-bit NF4 + QLoRA |
| Ảnh nghiêng (lateral) | Không dùng | **Chuyên gia lateral R1** hiệu chỉnh đầu ra phân loại ở ca có cả ảnh thẳng và ảnh nghiêng |
| Bối cảnh trong lời nhắc | Không có | **Chỉ định chụp và FINDINGS của lần chụp trước** |
| Danh sách bất thường khi huấn luyện giai đoạn 2 | Dự đoán của MHCAC | **80% từ nhãn thật, 20% từ MHCAC**, để mô hình học cách dùng danh sách này |
| Cách tạo danh sách bất thường | Ngưỡng theo ROC (công thức 22) | Hai ngưỡng cho mỗi bất thường, chọn trên tập validation |
| Hàm đối chiếu ảnh – văn bản | ITC của BLIP-2 | ITC dạng sigmoid (SigLIP) + GradCache, chạy được batch 128 trên GPU 16 GB |
| Làm sạch văn bản đích | Không mô tả | Tách FINDINGS và bỏ dòng tiêu đề phiếu chụp |
| Đánh giá | Điểm ước lượng | Thêm khoảng tin cậy 95% bằng bootstrap và ngưỡng nhiễu giữa các seed |

---

## 3. Kiến trúc

```mermaid
flowchart TB
    subgraph IN["Đầu vào"]
        F["Ảnh thẳng PA/AP"]
        L["Ảnh nghiêng<br/>(nếu có)"]
        C["Chỉ định chụp +<br/>FINDINGS lần trước"]
    end

    subgraph S1["Giai đoạn 1 · Phân loại bất thường"]
        E["BioViL-T · PubMedCLIP · MedCLIP-Swin<br/>296 token × 1408 chiều"]
        Q["META-Former<br/>32 token ảnh"]
        M["MHCAC<br/>14 bất thường × 3 lớp"]
        X["Chuyên gia lateral<br/>Swin + LoRA"]
        R["Kết hợp R1<br/>ở đầu ra"]
    end

    subgraph S2["Giai đoạn 2 · Sinh báo cáo"]
        P["Lời nhắc<br/>token ảnh + danh sách bất thường + bối cảnh"]
        G["MedGemma 1.5 4B<br/>4-bit + QLoRA"]
    end

    F --> E
    E --> Q
    E --> M
    L --> X
    M --> R
    X --> R
    R --> O1["Kết quả phân loại"]
    R -->|"danh sách P / N / U"| P
    Q -->|"lớp chiếu tuyến tính"| P
    C --> P
    P --> G
    G --> O2["Báo cáo FINDINGS"]

    classDef out fill:#d7f0dd,stroke:#2e7d32,color:#111
    classDef new fill:#ffd9a0,stroke:#c77700,color:#111
    class O1,O2 out
    class L,C,X,R new
    style IN fill:#f6f8fa,stroke:#8c959f,color:#111
    style S1 fill:#f6f8fa,stroke:#8c959f,color:#111
    style S2 fill:#f6f8fa,stroke:#8c959f,color:#111
```

<sub>Ô màu cam là phần MERIT-CXR bổ sung so với META-CXR. Ô màu xanh lá là đầu ra.</sub>

### 3.1 Giai đoạn 1 – Phân loại bất thường

| Thành phần | Vai trò | Đầu ra |
|---|---|---|
| BioViL-T (ResNet50), 448 × 448 | Đặc trưng ảnh X-quang | 196 token |
| PubMedCLIP (ViT-B/32), 224 × 224 | Đặc trưng toàn cục và theo vùng | 50 token |
| MedCLIP (Swin-Tiny), 224 × 224 | Đặc trưng đa tầng | 50 token |
| META-Former (Q-Former) | Nén 296 token ảnh cho mô hình ngôn ngữ | 32 token |
| MHCAC, 6 tầng | Phân loại bằng expert token và cross-attention | 14 × 3 xác suất |

**Huấn luyện ba pha**, theo lịch của bài báo:

| Pha | Mục tiêu | Hàm mất mát |
|---|---|---|
| **1a** | Căn chỉnh ảnh – văn bản cho META-Former | ITC + ITM + LM |
| **1b** | Huấn luyện MHCAC; META-Former được đóng băng dần trong 10% bước đầu | Cross-entropy có trọng số + 0,3 contrastive + 0,7 orthogonality + 0,3 sparsity |
| **1c** | Huấn luyện chung, mở khóa một phần bộ mã hóa ảnh | Pha 1b + ITC + ITM + LM |

Mô hình thu được sau ba pha, chỉ đọc một ảnh cho mỗi ca chụp, được gọi là **OFF** trong tài liệu và mã nguồn (nghĩa là tắt hợp nhất đa góc chụp).

### 3.2 Chuyên gia lateral R1

Khoảng 37% ca trong tập test (1.196 / 3.269) có cả ảnh thẳng và ảnh nghiêng. R1 tận dụng ảnh nghiêng mà **không huấn luyện lại mô hình chính**:

- Một mô hình riêng (MedCLIP Swin-Tiny + LoRA) được huấn luyện trên ảnh nghiêng của 103.062 ca.
- Log xác suất của nó được cộng vào đầu ra của mô hình chính, với trọng số riêng cho từng bất thường *f* (công thức bên dưới).
- Ca chụp không có cặp ảnh thẳng – nghiêng giữ nguyên dự đoán của mô hình chính.

$$z_f = \log p_f^{\text{OFF}} + a_f \log p_f^{\text{lateral}} + b_f, \qquad 0 \le a_f \le 3$$

### 3.3 Giai đoạn 2 – Sinh báo cáo

MedGemma **không nhìn trực tiếp ảnh gốc**. Giống thiết kế của bài báo, thông tin hình ảnh chỉ đến qua 32 token của META-Former. Lời nhắc gồm:

1. 32 token ảnh, qua một lớp chiếu tuyến tính.
2. Danh sách bất thường dương tính, âm tính và không chắc chắn từ giai đoạn 1.
3. Chỉ định chụp của ca hiện tại.
4. FINDINGS của lần chụp gần nhất **trước đó** của cùng bệnh nhân, kèm số ngày cách nhau.

| Cấu hình | Giá trị |
|---|---|
| Mô hình | `google/medgemma-1.5-4b-it`, lượng tử hóa 4-bit NF4 |
| LoRA | r = 8, alpha = 16, chỉ đặt ở phần ngôn ngữ |
| Huấn luyện | 2 epoch, batch 2 × tích lũy 8, learning rate 3e-4 (LoRA) và 1e-3 (lớp chiếu) |
| Chọn checkpoint | Loss thấp nhất trên tập validation |
| Giải mã | Beam search 4, length penalty 2,0, tối đa 256 token mới |

---

## 4. Dữ liệu

Dự án dùng **MIMIC-CXR-JPG** với tập chia chính thức. Mỗi mẫu là một **ca chụp (study)**, không phải một ảnh, và các tập không trùng bệnh nhân.

| | Train | Validation | Test |
|---|---:|---:|---:|
| Bệnh nhân | 64.586 | 500 | 293 |
| Ca chụp | 222.758 | 1.808 | 3.269 |
| Ảnh | 368.960 | 2.991 | 5.159 |
| Ca dùng cho giai đoạn 2 (FINDINGS hợp lệ) | 170.370 | 1.360 | 2.800 |

**14 nhãn CheXpert:** No Finding, Enlarged Cardiomediastinum, Cardiomegaly, Lung Opacity, Lung Lesion, Edema, Consolidation, Pneumonia, Atelectasis, Pneumothorax, Pleural Effusion, Pleural Other, Fracture, Support Devices.

Ô nhãn trống được coi là âm tính như trong bài báo. Riêng ca chụp không có thông tin nhãn nào thì bị loại khỏi hàm mất mát phân loại.

> [!CAUTION]
> MIMIC-CXR là dữ liệu truy cập có kiểm soát của [PhysioNet](https://physionet.org/content/mimic-cxr-jpg/). Repo này **không chứa** ảnh, văn bản báo cáo, file chia tập, checkpoint hay dự đoán theo bệnh nhân. Bạn cần tự xin quyền truy cập. Không commit hoặc phân phối lại dữ liệu và mọi sản phẩm dẫn xuất.

---

## 5. Các chỉ số đánh giá

### Phân loại (giai đoạn 1)

Dự đoán là lớp có xác suất cao nhất trong ba lớp (argmax), theo giao thức của bài báo.

| Chỉ số | Ý nghĩa |
|---|---|
| **Precision có trọng số** | Trong các dự đoán của mô hình, bao nhiêu là đúng. Tính cho từng bất thường theo tần suất ba lớp, rồi lấy trung bình 14 bất thường |
| **Recall có trọng số** | Trong các nhãn thật, mô hình tìm ra được bao nhiêu |
| **F1 có trọng số** | Cân bằng giữa precision và recall, trung bình 14 bất thường |
| **F1-5** | F1 trung bình trên 5 bất thường: Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion |
| **AUROC** | Khả năng xếp hạng đúng, không phụ thuộc ngưỡng quyết định. Tính riêng cho từng lớp theo kiểu một lớp so với phần còn lại |

### Sinh báo cáo (giai đoạn 2)

| Chỉ số | Đo điều gì |
|---|---|
| **BLEU-1 / BLEU-4** | Mức trùng từ đơn / cụm 4 từ với báo cáo của bác sĩ |
| **METEOR** | Mức trùng từ, có xét từ đồng nghĩa và biến thể từ |
| **ROUGE-L** | Chuỗi con chung dài nhất |
| **CIDEr** | Mức trùng cụm từ, ưu tiên cụm từ mang nhiều thông tin |
| **BERTScore** | Mức gần nghĩa theo mô hình ngôn ngữ (`distilroberta-base`, có chuẩn hóa theo đường cơ sở) |
| **CheXbert F1** | Hiệu quả lâm sàng: báo cáo sinh ra có nêu đúng các bất thường như báo cáo của bác sĩ không. *Micro* gộp mọi bất thường, *macro* coi các bất thường ngang nhau |

Mọi chỉ số trên đều là **càng cao càng tốt**. Các chỉ số trùng từ không đo trực tiếp độ đúng về mặt y khoa, nên cần đọc cùng CheXbert F1.

---

## 6. Kết quả

Giá trị trong ngoặc vuông là khoảng tin cậy 95% bằng bootstrap theo ca chụp. Số của META-CXR lấy từ bài báo, vốn không công bố khoảng tin cậy.

### 6.1 Giai đoạn 1 – Phân loại

Tập test MIMIC-CXR, **3.269 ca chụp**, ba lớp, argmax:

| Chỉ số | META-CXR (bài báo) | OFF (không có R1) | **MERIT-CXR (OFF + R1)** |
|---|:---:|:---:|:---:|
| Precision có trọng số | **0,87** | 0,846 | 0,838 [0,834; 0,843] |
| Recall có trọng số | 0,78 | 0,781 | **0,801** [0,797; 0,805] |
| F1 có trọng số | 0,73 | 0,774 | **0,793** [0,789; 0,797] |
| F1-5 | **0,701** | 0,656 | 0,692 [0,684; 0,701] |
| AUROC Âm tính | – | 0,777 | 0,769 |
| AUROC Dương tính | – | 0,786 | 0,777 |
| AUROC Không chắc chắn | – | 0,645 | 0,666 |

**Đọc kết quả**

- F1 có trọng số cao hơn bài báo (0,793 so với 0,73), còn F1-5 và precision thấp hơn.
- R1 tăng F1 có trọng số thêm **+0,019** [+0,017; +0,021] và F1-5 thêm **+0,037** [+0,033; +0,041] so với OFF.
- Mức tăng này chủ yếu là **đổi một phần precision lấy recall**. AUROC lớp dương tính gộp toàn tập không tăng, nên đây chưa phải bằng chứng mô hình xếp hạng tốt hơn.
- Lợi ích của R1 đến chủ yếu từ việc ghép thêm một mô hình. Chúng tôi chưa xác lập được lợi ích *riêng* của ảnh nghiêng.

### 6.2 Giai đoạn 2 – Sinh báo cáo

Tập test MIMIC-CXR, **2.800 ca chụp** có FINDINGS hợp lệ, beam search 4:

| Chỉ số | META-CXR (bài báo) | (A) Cấu hình đầu vào của bài báo | (B) Thêm thay đổi giai đoạn 2 | **(C) MERIT-CXR đầy đủ** |
|---|:---:|:---:|:---:|:---:|
| BLEU-1 | 0,390 | 0,363 | 0,441 | **0,442** |
| BLEU-4 | 0,102 | 0,100 | 0,195 | **0,196** |
| METEOR | 0,173 | 0,143 | 0,193 | **0,194** |
| ROUGE-L | 0,280 | 0,268 | 0,357 | **0,358** |
| CIDEr | 0,291 | 0,160 | 0,431 | **0,437** |
| BERTScore | 0,426 | 0,371 | 0,469 | **0,471** |
| CheXbert F1 micro, 14 bất thường | – | 0,493 | 0,556 | **0,565** |
| CheXbert F1 macro, 14 bất thường | 0,428 \* | 0,318 | 0,427 | 0,427 |
| CheXbert F1 micro, 5 bất thường | – | 0,543 | 0,599 | **0,607** |
| CheXbert F1 macro, 5 bất thường | – | 0,475 | 0,536 | 0,536 |

- **(A)** Giai đoạn 1 là OFF. Lời nhắc và cách tạo danh sách bất thường theo bài báo, không có bối cảnh. Mô hình ngôn ngữ vẫn là MedGemma 4B.
- **(B)** Như (A), thêm chỉ định chụp, FINDINGS lần trước, 80% danh sách bất thường từ nhãn thật khi huấn luyện, learning rate 3e-4 và quy tắc hai ngưỡng. Không có R1.
- **(C)** Như (B), thêm R1. Đây là kết quả chính của dự án.
- **\*** Bài báo dùng bộ gán nhãn CheXpert, chúng tôi dùng CheXbert, nên chỉ so sánh gần đúng.

**Từng phần đóng góp bao nhiêu?** So sánh ghép cặp trên cùng 2.800 ca:

| So sánh | BERTScore | CheXbert F1 micro | Kết luận |
|---|:---:|:---:|---|
| Cả gói thay đổi giai đoạn 2 (B − A) | **+0,098** [+0,092; +0,104] | **+0,063** [+0,052; +0,074] | Cải thiện rõ, vượt xa ngưỡng nhiễu |
| Thêm R1 (C − B) | +0,002 [−0,001; +0,005] | +0,008 [+0,001; +0,016] | Chưa phân biệt được với nhiễu |

<sub>Ngưỡng nhiễu giữa các seed của giai đoạn 2: BERTScore 0,0054 và CheXbert F1 micro 0,0192.</sub>

**Đọc kết quả**

- Gói thay đổi ở giai đoạn 2 cải thiện mọi chỉ số. Đây là hiệu quả của **cả gói**; chúng tôi chưa tách riêng từng phần trong gói ở lần huấn luyện đầy đủ.
- Phần cao hơn bài báo gắn với việc mô hình có thêm thông tin đầu vào. Nó **không chứng minh** kênh ảnh của MERIT-CXR tốt hơn META-CXR.
- F1 lâm sàng macro ngang bài báo (0,427 so với 0,428).

### 6.3 Hợp nhất đa góc chụp (View Fusion)

Repo còn có khối View Fusion, trộn đặc trưng ảnh thẳng và ảnh nghiêng ngay trong mô hình. Trong các thí nghiệm đã chạy, chúng tôi **chưa chứng minh được** việc bật khối này tốt hơn tắt một cách ổn định giữa các seed. Vì vậy pipeline báo cáo tắt khối này và dùng R1. Mã nguồn được giữ lại để nghiên cứu tiếp.

**Báo cáo chi tiết:** [Giai đoạn 1](docs/BAO_CAO_STAGE1_ARGMAX_2026-11-27.md) · [So sánh với bài báo](docs/SO_SANH_VOI_BAI_BAO.md) · [Pipeline chính](docs/handoff/PLAN-2026-11-27-main-pipeline-eval.md) · [Tái hiện cấu hình bài báo](docs/handoff/PLAN-2026-11-30-stage2-paper-repro.md) · [Đóng góp của giai đoạn 2](docs/handoff/PLAN-2026-12-01-stage2-off-context.md)

---

## 7. Cài đặt

**Yêu cầu:** Linux, Python 3.11, GPU NVIDIA 16 GB (các kết quả trên chạy với một RTX 5060 Ti), quyền truy cập MIMIC-CXR-JPG và [MedGemma](https://huggingface.co/google/medgemma-1.5-4b-it) trên Hugging Face. Giai đoạn 1 còn cần trọng số MedCLIP Swin-Tiny, đặt đường dẫn ở `model.swin.weights_path` trong file YAML.

```bash
git clone https://github.com/minhphuong150505/MERIT-CXR.git
cd MERIT-CXR

python3.11 -m venv .venv
source .venv/bin/activate

# Cài PyTorch trước, đúng phiên bản CUDA của GPU
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu129

# Cài phần còn lại. requirements-stage2.txt đã bao gồm requirements-stage1.txt
grep -hvE '^(torch|torchvision)==|^-r ' requirements-stage1.txt requirements-stage2.txt > /tmp/requirements.txt
pip install -r /tmp/requirements.txt

huggingface-cli login          # MedGemma yêu cầu chấp nhận điều khoản
```

> [!NOTE]
> File requirements ghim `torch==2.5.1`, bản này không hỗ trợ GPU dòng RTX 50. Các lệnh trên vì thế cài PyTorch riêng và bỏ qua hai dòng ghim đó.

**Cấu hình đường dẫn:**

```bash
cp configs/env_config.yaml.example configs/env_config.yaml
# Sửa data_root, output_dir và checkpoint_dir. Không commit file này.
```

`data_root` phải chứa trực tiếp thư mục `files/` của MIMIC-CXR-JPG. Cấu trúc đầy đủ được mô tả trong [file mẫu](configs/env_config.yaml.example).

---

## 8. Cách chạy

```mermaid
flowchart LR
    A["1 · Tiền xử lý"] --> B["2 · Huấn luyện<br/>giai đoạn 1"]
    B --> C["3 · Chấm điểm<br/>và chọn ngưỡng"]
    C --> D["4 · Chuyên gia<br/>lateral R1"]
    D --> E["5 · Huấn luyện<br/>giai đoạn 2"]
    E --> F["6 · Sinh báo cáo<br/>và chấm điểm"]
```

### Bước 1 – Tiền xử lý dữ liệu

```bash
python preporcessing/preprocess_mimic_cxr.py \
  --raw-dir <thư_mục_csv_gốc> \
  --reports-root <mimic-cxr-reports/files> \
  --output-dir <data_root>/processed/full_allviews

python scripts/vm_preflight.py --stage 1      # kiểm tra GPU, RAM, đĩa và đường dẫn
```

Đặt `processed_dir` trong `configs/env_config.yaml` trỏ tới thư mục vừa tạo.

### Bước 2 – Huấn luyện giai đoạn 1

```bash
# Mô hình OFF: tắt hợp nhất đa góc chụp ở pha 1b và 1c
OFF="run.phases.phase1b.epochs=5"
for p in phase1b phase1c; do
  OFF="$OFF run.phases.$p.model.multi_view=false"
  OFF="$OFF run.phases.$p.model.loss.lambda_mpc=0.0"
  OFF="$OFF run.phases.$p.model.loss.lambda_view_consistency=0.0"
done

ROOT=$HOME/run_off PY=$(which python) \
PHASES="phase1a phase1b phase1c" EXTRA_OPTS="$OFF" \
  bash scripts/run_stage1_phases.sh
```

Nếu bị gián đoạn, chạy lại cùng lệnh với `RESUME=1`.

### Bước 3 – Chấm điểm và chọn ngưỡng

Các file `.npz` là dự đoán do bước 2 ghi ra trong thư mục của từng pha.

```bash
# Chấm điểm theo giao thức bài báo (argmax)
python scripts/evaluate_stage1.py \
  --predictions <test_predictions.npz> --output-dir <kết_quả_giai_đoạn_1>

# Chọn hai ngưỡng cho mỗi bất thường, CHỈ trên validation, để dùng ở giai đoạn 2
python scripts/calibrate_thresholds.py --rule cutpoints \
  --predictions <val_predictions.npz> --output <cutpoints.json>
```

Ngưỡng chỉ đúng cho checkpoint đã tạo ra nó. Không dùng lại ngưỡng của một lần huấn luyện khác.

### Bước 4 – Chuyên gia lateral R1 (tùy chọn)

| Thứ tự | Script | Việc thực hiện |
|:---:|---|---|
| 1 | `scripts/lateral_lora_cache.py` | Chuẩn bị ảnh của các ca có cặp ảnh thẳng – nghiêng |
| 2 | `scripts/lateral_lora_fit.py` | Huấn luyện Swin + LoRA trên ảnh nghiêng |
| 3 | `scripts/residual_stack.py` | Tìm trọng số kết hợp và chấm OFF + R1 |
| 4 | `scripts/r1_stage1_table.py` | Lập bảng kết quả kèm khoảng tin cậy |
| 5 | `scripts/r1_stage2_cues.py` | Xuất danh sách bất thường theo R1 cho giai đoạn 2 |
| 6 (tuỳ chọn) | `scripts/r1_eq22_cues.py` | Đổi file của bước 5 sang ngưỡng Eq. 22 của bài báo, dùng với `--cue-rule paper_thresholds` |

Tham số đầy đủ nằm trong [tài liệu R1](docs/handoff/PLAN-2026-11-04-residual-lateral.md).

### Bước 5 – Huấn luyện giai đoạn 2

```bash
COMMON=(
  --pipeline-mode meta_cxr_qformer_with_mhcac_prompt
  --prompt-style paper_context
  --cue-rule cutpoints --threshold-path <cutpoints.json>
  --stage1-checkpoint <phase1c/.../checkpoint_best.pth>
  --stage1-options model.multi_view=false model.loss.lambda_mpc=0.0 model.loss.lambda_view_consistency=0.0
)

python training/run_medgemma_qlora.py "${COMMON[@]}" \
  --section-mode findings_only \
  --train-cues oracle_mix --train-cue-model-share 0.2 \
  --train-epochs 2 --batch-size 2 --grad-accum 8 --lora-lr 3e-4 \
  --cue-override-train <r1_train.npz> --cue-override-val <r1_val.npz> \
  --save-every-updates 32 --skip-test --no-upload \
  --output-dir <thư_mục_giai_đoạn_2>
```

Nếu không dùng R1, bỏ hai cờ `--cue-override-*`. Trên RTX 5060 Ti, hai epoch mất khoảng 49 giờ. Muốn thử nhanh, thêm `--train-limit 500 --val-limit 10` và dùng một thư mục đầu ra khác.

### Bước 6 – Sinh báo cáo và chấm điểm

```bash
# Dùng lại biến COMMON của bước 5. --limit 0 nghĩa là toàn bộ tập test (mặc định chỉ 300 ca)
python scripts/generate_stage2_reports.py "${COMMON[@]}" \
  --adapter <thư_mục_giai_đoạn_2>/adapters/medgemma_qlora_meta_cxr_qformer_with_mhcac_prompt \
  --cue-override <r1_test.npz> \
  --split test --limit 0 \
  --num-beams 4 --length-penalty 2.0 --max-new-tokens 256 \
  --output-dir <báo_cáo_sinh_ra>

# BLEU, METEOR, ROUGE-L, CIDEr, BERTScore
python scripts/score_stage2_paper_protocol.py \
  --pred merit=<báo_cáo_sinh_ra>/generated_test.jsonl --output <điểm_nlg.json>

# CheXbert F1, chạy trong môi trường Python riêng (xem hướng dẫn ở đầu script)
python scripts/score_ce_chexbert.py \
  --pred merit=<báo_cáo_sinh_ra>/generated_test.jsonl --output <điểm_chexbert.json>
```

### Kiểm thử

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest tests/ -q
```

Trên máy huấn luyện với đầy đủ thư viện (27/11/2026): 1.244 test đạt, 0 lỗi, 2 bỏ qua. Bộ test chạy trên CPU và không thay thế việc chạy thử trên GPU.

Nếu pytest báo `No module named 'tests.…'`, hãy đổi tên thư mục `tests` mà gói `iterative-stratification` cài vào `site-packages`.

---

## 9. Cấu trúc repo

```text
MERIT-CXR/
├── pretraining/        Huấn luyện giai đoạn 1 và cấu hình YAML
├── mhcac/              Bộ phân loại MHCAC, các hàm mất mát, View Fusion
├── vision_encoders/    PubMedCLIP, MedCLIP-Swin, RAD-DINO, LoRA
├── biovil_t/           Bộ mã hóa BioViL-T
├── model/lavis/        Bản tùy biến của LAVIS / BLIP-2 (Q-Former, dataset, runner)
├── training/           Huấn luyện giai đoạn 2
│   ├── dataio/         Đọc dữ liệu, bối cảnh lâm sàng, danh sách bất thường
│   ├── medgemma/       Đưa token ảnh vào MedGemma
│   ├── evaluation/     Chỉ số phân loại và sinh báo cáo, bootstrap
│   └── explainability/ Giải thích mô hình theo từng câu
├── stage2/prompts/     Xây dựng lời nhắc có cấu hình
├── preporcessing/      Tách FINDINGS và tạo file chia tập
├── scripts/            Lệnh huấn luyện R1, sinh báo cáo, chấm điểm
├── configs/            Đường dẫn máy, ngưỡng và cấu hình lời nhắc
├── tests/              Bộ kiểm thử CPU
├── docs/               Báo cáo kết quả và kế hoạch thí nghiệm
└── struct/             Tài liệu chi tiết cho từng file mã nguồn
```

**Đọc thêm:** [Bản đồ mã nguồn](struct/HOME.md) · [Các chế độ giai đoạn 2](docs/STAGE2_PIPELINE_MODES.md) · [Cache đặc trưng](docs/FEATURE_CACHE.md) · [Bảo vệ dữ liệu trong notebook](docs/notebook_privacy.md)

<sub>README trước đây chứa toàn bộ nhật ký thí nghiệm, kể cả các hướng không thành công. Xem lại bằng <code>git show cb2844a:README.md</code>.</sub>

---

## 10. Hạn chế

- **Khác điều kiện với bài báo.** Giai đoạn 2 đọc thêm bối cảnh, dùng mô hình ngôn ngữ khác và chấm trên 2.800 ca có FINDINGS hợp lệ.
- **Một seed cho mỗi lần huấn luyện đầy đủ.** Khoảng tin cậy bootstrap chỉ phản ánh nhiễu lấy mẫu của tập test, không bao gồm nhiễu giữa các lần huấn luyện.
- **Token ảnh bị trùng lặp.** Ở checkpoint giai đoạn 1 đã phân tích, 32 token của META-Former gần như giống nhau, làm giảm lượng thông tin hình ảnh đến được mô hình ngôn ngữ.
- **Bất thường hiếm còn yếu**, đặc biệt là Fracture, Pleural Other và Enlarged Cardiomediastinum.
- **Nhãn CheXpert được gán tự động** nên có nhiễu, và được dùng cho cả huấn luyện lẫn đánh giá.
- **MedCLIP được tiền huấn luyện trên MIMIC-CXR và CheXpert.** Không kiểm chứng được tập test đã bị loại khỏi quá trình đó hay chưa.
- **Chưa đo:** RadGraph, RadCliQ, đánh giá ngoài phân phối trên IU-Xray và CheXpert, và đánh giá của bác sĩ.

---

## 11. Trích dẫn và ghi nhận

Nếu dùng mã nguồn này, vui lòng trích dẫn bài báo gốc META-CXR:

```bibtex
@article{edirisinghe2025metacxr,
  title     = {Chest X-Ray Report Generation Using Abnormality Guided Vision Language Model},
  author    = {Edirisinghe, D. and Nimalsiri, W. and Hennayake, M. and Meedeniya, D. and Lim, G.},
  journal   = {IEEE Access},
  volume    = {13},
  pages     = {157651--157673},
  year      = {2025},
  publisher = {IEEE},
  doi       = {10.1109/ACCESS.2025.3606961}
}
```

Cảm ơn nhóm tác giả [META-CXR](https://github.com/DasithEdirisinghe/META-CXR), cùng các dự án [LAVIS / BLIP-2](https://github.com/salesforce/LAVIS), BioViL-T, PubMedCLIP, MedCLIP, [MedGemma](https://huggingface.co/google/medgemma-1.5-4b-it), CheXbert và MIMIC-CXR.

**Giấy phép.** Repo hiện chưa có file giấy phép chung. Phần LAVIS giữ [giấy phép BSD 3-Clause](model/lavis/LICENSE.txt). Các mô hình và bộ dữ liệu khác tuân theo điều khoản riêng của từng dự án.
