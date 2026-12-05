---
title: VAI TRÒ CỦA ẢNH LATERAL TRONG PIPELINE
subtitle: Phần bổ sung cho luận văn, giai đoạn 1 (phân loại 14 bệnh, ba lớp), số liệu ngày 07/11/2026
data: so_lieu.json
chapter_new_page: false
---

# Vai trò của ảnh lateral trong pipeline

## Bối cảnh
Một nghiên cứu X-quang ngực trong MIMIC-CXR có thể gồm ảnh thẳng (PA hoặc AP) và ảnh nghiêng (lateral). Trong tập kiểm tra
gồm {{fusion.all.n|n}} nghiên cứu, có {{step3.groups.PL|n}} nghiên cứu có đủ một ảnh thẳng làm ảnh chính và một ảnh nghiêng
làm ảnh phụ, gọi là nhóm PL; {{step3.groups.F1|n}} nghiên cứu chỉ có ảnh thẳng và {{step3.groups.other|n}} nghiên cứu thuộc các
tổ hợp khác. Mục tiêu ban đầu của luận văn là dùng ảnh nghiêng như một nguồn thông tin bổ sung, thông qua mô-đun hợp nhất
nhiều góc chụp (View Fusion). Chương này trình bày ảnh nghiêng hiện được dùng ở đâu trong pipeline, đóng góp đo được bao nhiêu
và những giới hạn của kết luận. Mọi kết quả đều theo giao thức ba lớp Âm tính, Dương tính, Không chắc chắn cho 14 bệnh của CheXpert.

## Hướng thứ nhất: hợp nhất nhiều góc chụp trong giai đoạn 1
Mô hình giai đoạn 1 được báo cáo bật View Fusion: đặc trưng của ảnh nghiêng được đưa vào đặc trưng của ảnh chính bằng chú ý
chéo trước khi vào bộ phân loại MHCAC. Để biết ảnh nghiêng có đóng góp hay không, mô hình được huấn luyện lại với cùng công thức
nhưng tắt toàn bộ phần đa góc chụp (gọi là OFF), rồi so sánh từng cặp trên cùng các nghiên cứu kiểm tra.

::table So sánh mô hình bật hợp nhất (ON) và tắt hợp nhất (OFF) trên tập kiểm tra, quyết định argmax
::widths 4, 3, 2, 2, 5,5
::font 10.5
| Nhóm nghiên cứu | Độ đo | ON | OFF | ON trừ OFF, KTC 95% |
|---|---|---|---|---|
| Toàn bộ, n = {{fusion.all.n|n}} | F1 năm bệnh | {{fusion.all.mean_weighted_f1_5.on|f4}} | {{fusion.all.mean_weighted_f1_5.off|f4}} | {{fusion.all.mean_weighted_f1_5.d|sf4}} [{{fusion.all.mean_weighted_f1_5.lo|sf4}}; {{fusion.all.mean_weighted_f1_5.hi|sf4}}] |
| Toàn bộ | F1 có trọng số | {{fusion.all.weighted_f1.on|f4}} | {{fusion.all.weighted_f1.off|f4}} | {{fusion.all.weighted_f1.d|sf4}} [{{fusion.all.weighted_f1.lo|sf4}}; {{fusion.all.weighted_f1.hi|sf4}}] |
| Toàn bộ | AUROC trung bình | {{fusion.all.auroc_mean.on|f4}} | {{fusion.all.auroc_mean.off|f4}} | {{fusion.all.auroc_mean.d|sf4}} [{{fusion.all.auroc_mean.lo|sf4}}; {{fusion.all.auroc_mean.hi|sf4}}] |
| Một ảnh, n = {{fusion.views_1.n|n}} | F1 năm bệnh | {{fusion.views_1.mean_weighted_f1_5.on|f4}} | {{fusion.views_1.mean_weighted_f1_5.off|f4}} | {{fusion.views_1.mean_weighted_f1_5.d|sf4}} [{{fusion.views_1.mean_weighted_f1_5.lo|sf4}}; {{fusion.views_1.mean_weighted_f1_5.hi|sf4}}] |
| Hai ảnh, n = {{fusion.views_2.n|n}} | F1 năm bệnh | {{fusion.views_2.mean_weighted_f1_5.on|f4}} | {{fusion.views_2.mean_weighted_f1_5.off|f4}} | {{fusion.views_2.mean_weighted_f1_5.d|sf4}} [{{fusion.views_2.mean_weighted_f1_5.lo|sf4}}; {{fusion.views_2.mean_weighted_f1_5.hi|sf4}}] |
::note Bootstrap ghép cặp theo nghiên cứu, 1.000 lần lặp, hạt giống 16. Một lần huấn luyện cho mỗi nhánh. F1 năm bệnh là trung bình F1 có trọng số của Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion.

Nhánh ON cao hơn nhánh OFF {{fusion.all.mean_weighted_f1_5.d|sf4}} về F1 năm bệnh trên toàn tập kiểm tra. Tuy nhiên mức tăng
trên các nghiên cứu chỉ có một ảnh ({{fusion.views_1.mean_weighted_f1_5.d|sf4}}) gần như bằng mức tăng trên các nghiên cứu có
hai ảnh ({{fusion.views_2.mean_weighted_f1_5.d|sf4}}). Ở nhóm một ảnh, mô-đun hợp nhất không nhận được ảnh phụ nào, nên phần
chênh lệch này không thể đến từ ảnh nghiêng mà đến từ các thành phần khác đi kèm gói đa góc chụp hoặc từ dao động giữa các lần
huấn luyện. AUROC trung bình chênh {{fusion.all.auroc_mean.d|sf4}} với khoảng tin cậy chứa 0. Các biến thể hợp nhất khác được thử
sau đó (tăng xác suất bỏ ảnh phụ, chỉ hợp nhất luồng Swin, hợp nhất muộn ở mức logit với ba cách huấn luyện, đưa token ảnh phụ
thẳng vào MHCAC) đều không vượt được nhánh OFF trên tập thẩm định khi tính cả ngưỡng nhiễu giữa các hạt giống. Vì vậy luận văn
không khẳng định View Fusion giúp ích nhờ ảnh nghiêng.
::check abs(D["fusion"]["views_1"]["mean_weighted_f1_5"]["d"] - D["fusion"]["views_2"]["mean_weighted_f1_5"]["d"]) < 0.002 | Văn bản nói mức tăng ở nhóm một ảnh và hai ảnh gần như bằng nhau
::check D["fusion"]["views_1"]["mean_weighted_f1_5"]["lo"] > 0 | Văn bản ngụ ý nhóm một ảnh cũng tăng
::check D["fusion"]["all"]["auroc_mean"]["lo"] < 0 < D["fusion"]["all"]["auroc_mean"]["hi"] | Văn bản nói KTC của AUROC chứa 0

## Hướng thứ hai: chuyên gia ảnh nghiêng ghép ở đầu ra
### Phương pháp
Hướng này giữ nguyên mô hình OFF, tức mô hình không nhìn ảnh nghiêng, và thêm một mô hình riêng chỉ đọc ảnh nghiêng, gọi là
chuyên gia L. Chuyên gia L dùng bộ mã hóa Swin-Tiny của MedCLIP được tinh chỉnh bằng LoRA, cộng một đầu phân loại chú ý, dự đoán
xác suất ba lớp cho 14 bệnh. Chuyên gia được huấn luyện trên {{b2a.n_train_pl|n}} nghiên cứu PL của tập huấn luyện, với ba hạt
giống, mỗi hạt giống gồm hai mô hình theo kiểu chia đôi chéo. Với mỗi bệnh f, dự đoán cuối cùng của một nghiên cứu PL là
log p_ON = log p_OFF + a(f) · log p_L + b(f), sau đó chuẩn hóa softmax, trong đó a(f) nằm trong đoạn từ 0 đến 3 và b(f) là độ lệch
theo lớp. Các tham số này, gọi chung là R1, được ước lượng trên toàn bộ {{b2a.n_pl|n}} nghiên cứu PL của tập thẩm định. Mọi nghiên
cứu không thuộc nhóm PL giữ nguyên dự đoán của OFF. Như vậy ảnh nghiêng chỉ tác động lên khoảng {{step3.groups.PL / fusion.all.n|pct0}}
số nghiên cứu kiểm tra.

Độ đo quyết định, chốt trước khi chạy, là trung bình AP của lớp Dương tính trên năm bệnh chính, ký hiệu AP_pos(T), tính trên nhóm
PL. Ba hiệu được xem xét: D1 là R1 trừ OFF; D2 là mức tăng của chuyên gia L khi đã có một chuyên gia đối chứng C cùng kiến trúc
nhưng đọc ảnh thẳng, dùng để tách đóng góp riêng của ảnh nghiêng khỏi lợi ích chung của việc ghép thêm một mô hình; Dperm là R1
khi ảnh nghiêng bị xáo trộn giữa các nghiên cứu. Một khẳng định chỉ được đưa ra khi cận dưới khoảng tin cậy lớn hơn 0 và mức chênh
vượt ngưỡng nhiễu giữa các hạt giống chia cho căn bậc hai của 3.

### Kết quả trên nhóm PL của tập kiểm tra
::table Chuyên gia ảnh nghiêng ghép ở đầu ra, nhóm PL của tập kiểm tra, n = 1.196
::widths 6,5, 3, 7
::font 10.5
| Đại lượng | Giá trị | Ghi chú |
|---|---|---|
| AP_pos(T) của OFF | {{step3.off_ap|f4}} | mô hình không dùng ảnh nghiêng |
| AP_pos(T) của OFF + R1 | {{step3.on_ap|f4}} | |
| AP_pos(T) của chuyên gia L đứng riêng | {{step3.l_alone_ap|f4}} | thấp hơn OFF |
| D1 = R1 trừ OFF | {{step3.D1.delta|sf4}} | KTC [{{step3.D1.lo|sf4}}; {{step3.D1.hi|sf4}}], ngưỡng {{step3.D1.nb_over_sqrt_k|f4}} |
| Rào chắn trên chín bệnh còn lại | {{step3.guard.delta|sf4}} | KTC [{{step3.guard.lo|sf4}}; {{step3.guard.hi|sf4}}] |
| Dperm, ảnh nghiêng bị xáo trộn | {{step3.Dperm.delta|sf4}} | KTC [{{step3.Dperm.lo|sf4}}; {{step3.Dperm.hi|sf4}}] |
| AUROC Dương tính trung bình, R1 trừ OFF | {{step3.auroc_pos.delta|sf4}} | KTC [{{step3.auroc_pos.lo|sf4}}; {{step3.auroc_pos.hi|sf4}}] |
| F1 có trọng số theo ngưỡng cắt | {{step3.cut_off.weighted_f1|f4}} và {{step3.cut_on.weighted_f1|f4}} | OFF và OFF + R1 |
| F1 năm bệnh theo ngưỡng cắt | {{step3.cut_off.f1_5|f4}} và {{step3.cut_on.f1_5|f4}} | OFF và OFF + R1 |
::note Ba hạt giống của chuyên gia, bootstrap ghép cặp theo nghiên cứu, 2.000 lần lặp, hạt giống 16. Tham số R1 và ngưỡng cắt ước lượng trên tập thẩm định; tập kiểm tra chỉ được đọc một lần cho ứng viên này.

Trên nhóm PL, ghép chuyên gia ảnh nghiêng làm AP_pos(T) tăng {{step3.D1.delta|sf4}}, cận dưới khoảng tin cậy
{{step3.D1.lo|sf4}} lớn hơn 0 và lớn hơn ngưỡng nhiễu {{step3.D1.nb_over_sqrt_k|f4}}; rào chắn trên các bệnh còn lại không giảm.
Khi ảnh nghiêng bị xáo trộn giữa các nghiên cứu, kết quả giảm {{step3.Dperm.delta|sf4}}, cho thấy chính ảnh nghiêng của nghiên cứu
đó mang thông tin hữu ích hơn một ảnh nghiêng bất kỳ. Theo từng bệnh, mức tăng rõ nhất ở Cardiomegaly
({{step3.perT.Cardiomegaly.delta|sf4}}), Pleural Effusion ({{D["step3"]["perT"]["Pleural Effusion"]["delta"]|sf4}}) và Atelectasis
({{step3.perT.Atelectasis.delta|sf4}}), cả ba có p sau hiệu chỉnh Holm nhỏ hơn 0,05; Edema và Consolidation có khoảng tin cậy chứa 0.
::check D["step3"]["D1"]["lo"] > 0 and D["step3"]["D1"]["delta"] > D["step3"]["D1"]["nb_over_sqrt_k"] | D1 không qua quy tắc
::check D["step3"]["guard"]["delta"] >= -D["step3"]["guard"]["nb_over_sqrt_k"] | Rào chắn không qua
::check D["step3"]["Dperm"]["hi"] < 0 | Văn bản nói xáo trộn ảnh nghiêng làm giảm có ý nghĩa
::check all(D["step3"]["perT"][k]["holm_p"] < 0.05 for k in ("Cardiomegaly", "Pleural Effusion", "Atelectasis")) | Ba bệnh không đạt Holm
::check all(D["step3"]["perT"][k]["lo"] < 0 for k in ("Edema", "Consolidation")) | Edema hoặc Consolidation có KTC không chứa 0
::check D["step3"]["l_alone_ap"] < D["step3"]["off_ap"] | Văn bản nói chuyên gia L đứng riêng thấp hơn OFF

### Đóng góp riêng của ảnh nghiêng chưa được xác lập
Hiệu D2 được đo trên tập thẩm định, n = {{b2a.n_pl|n}} nghiên cứu PL, với R1 ước lượng trên tập huấn luyện. D2 bằng
{{b2a.D2.delta|sf4}}, khoảng tin cậy [{{b2a.D2.lo|sf4}}; {{b2a.D2.hi|sf4}}] chứa 0. Nói cách khác, chưa phân biệt được phần lợi của
ảnh nghiêng với phần lợi của việc ghép thêm một mô hình thứ hai, nên kết luận được phân loại là một phần: lợi ích chủ yếu đến từ
việc ghép thêm một mô hình. Một biến thể cho trọng số a(f) phụ thuộc vào entropy của dự đoán OFF, để ảnh nghiêng đóng góp nhiều hơn
khi ảnh thẳng không chắc chắn, cũng được thử: so với R1, mức chênh là {{r1h.DH.delta|sf4}}, khoảng tin cậy
[{{r1h.DH.lo|sf4}}; {{r1h.DH.hi|sf4}}] chứa 0, nên không được giữ lại.
::check D["b2a"]["D2"]["lo"] < 0 < D["b2a"]["D2"]["hi"] | D2 có KTC không chứa 0
::check D["r1h"]["DH"]["lo"] < 0 < D["r1h"]["DH"]["hi"] | DH có KTC không chứa 0

## Chỉ số gộp trên toàn tập và hiệu chỉnh theo nhóm
Khi tính AUROC trên toàn tập, gộp nhóm PL với các nghiên cứu còn lại, R1 thô làm AUROC Dương tính trung bình giảm. Thí nghiệm
chẩn đoán thay điểm của nhóm PL theo hai cách: giữ thứ hạng của OFF nhưng dùng tập giá trị điểm của R1 (chỉ đổi thang), và giữ
thứ hạng của R1 nhưng dùng tập giá trị của OFF (chỉ đổi thứ hạng). Cách sửa là hiệu chỉnh Platt một chiều cho từng nhóm (PL và
ngoài PL), từng bệnh và từng kênh điểm, ước lượng trên tập huấn luyện và áp cho cả OFF lẫn R1. Phép biến đổi đơn điệu chặt nên mọi
chỉ số bên trong từng nhóm giữ nguyên; quyết định ba lớp theo ngưỡng cắt cũng không đổi.

::table AUROC Dương tính trung bình 14 bệnh, gộp toàn tập
::widths 6, 5,25, 5,25
::font 10.5
| Hiệu | Thẩm định, n = {{calib_val.n|n}} | Kiểm tra, n = {{calib_test.n|n}} |
|---|---|---|
| R1 thô trừ OFF | {{calib_val.diffs.R1-OFF.delta|sf4}} [{{calib_val.diffs.R1-OFF.lo|sf4}}; {{calib_val.diffs.R1-OFF.hi|sf4}}] | {{calib_test.diffs.R1-OFF.delta|sf4}} [{{calib_test.diffs.R1-OFF.lo|sf4}}; {{calib_test.diffs.R1-OFF.hi|sf4}}] |
| Chỉ đổi thang | {{calib_val.diffs.scale-OFF.delta|sf4}} [{{calib_val.diffs.scale-OFF.lo|sf4}}; {{calib_val.diffs.scale-OFF.hi|sf4}}] | {{calib_test.diffs.scale-OFF.delta|sf4}} [{{calib_test.diffs.scale-OFF.lo|sf4}}; {{calib_test.diffs.scale-OFF.hi|sf4}}] |
| Chỉ đổi thứ hạng | {{calib_val.diffs.rank-OFF.delta|sf4}} [{{calib_val.diffs.rank-OFF.lo|sf4}}; {{calib_val.diffs.rank-OFF.hi|sf4}}] | {{calib_test.diffs.rank-OFF.delta|sf4}} [{{calib_test.diffs.rank-OFF.lo|sf4}}; {{calib_test.diffs.rank-OFF.hi|sf4}}] |
| OFF hiệu chỉnh trừ OFF | {{calib_val.diffs.OFF_cal-OFF.delta|sf4}} [{{calib_val.diffs.OFF_cal-OFF.lo|sf4}}; {{calib_val.diffs.OFF_cal-OFF.hi|sf4}}] | {{calib_test.diffs.OFF_cal-OFF.delta|sf4}} [{{calib_test.diffs.OFF_cal-OFF.lo|sf4}}; {{calib_test.diffs.OFF_cal-OFF.hi|sf4}}] |
| R1 hiệu chỉnh trừ OFF hiệu chỉnh | {{calib_val.diffs.R1_cal-OFF_cal.delta|sf4}} [{{calib_val.diffs.R1_cal-OFF_cal.lo|sf4}}; {{calib_val.diffs.R1_cal-OFF_cal.hi|sf4}}] | {{calib_test.diffs.R1_cal-OFF_cal.delta|sf4}} [{{calib_test.diffs.R1_cal-OFF_cal.lo|sf4}}; {{calib_test.diffs.R1_cal-OFF_cal.hi|sf4}}] |
| **R1 hiệu chỉnh trừ OFF** | **{{calib_val.diffs.R1_cal-OFF.delta|sf4}} [{{calib_val.diffs.R1_cal-OFF.lo|sf4}}; {{calib_val.diffs.R1_cal-OFF.hi|sf4}}]** | **{{calib_test.diffs.R1_cal-OFF.delta|sf4}} [{{calib_test.diffs.R1_cal-OFF.lo|sf4}}; {{calib_test.diffs.R1_cal-OFF.hi|sf4}}]** |
::note Bootstrap ghép cặp theo nghiên cứu trên toàn tập, 2.000 lần lặp, hạt giống 16, trung bình ba hạt giống của chuyên gia. OFF là mô hình chưa hiệu chỉnh, tức số đang báo cáo. Tập kiểm tra được đọc thêm một lần, khai báo trước là chỉ phục vụ hiệu chuẩn.

Chỉ đổi thang đã làm AUROC gộp giảm nhiều hơn cả R1 thô, trong khi chỉ đổi thứ hạng làm AUROC gộp tăng, trên cả hai tập. Như vậy
mức giảm của chỉ số gộp là do điểm của nhóm PL và nhóm còn lại nằm trên hai thang khác nhau, không phải do R1 xếp hạng kém. Sau
hiệu chỉnh theo nhóm, R1 cao hơn OFF đang báo cáo {{calib_test.diffs.R1_cal-OFF.delta|sf4}} trên tập kiểm tra, cận dưới khoảng tin
cậy lớn hơn 0. Cần lưu ý khoảng một nửa mức này ({{calib_test.diffs.OFF_cal-OFF.delta|sf4}}) đến từ việc hiệu chỉnh chính OFF;
phần riêng của R1 khi cả hai nhánh cùng được hiệu chỉnh là {{calib_test.diffs.R1_cal-OFF_cal.delta|sf4}}.
::check all(D[s]["diffs"]["scale-OFF"]["delta"] < D[s]["diffs"]["R1-OFF"]["delta"] for s in ("calib_val", "calib_test")) | Chỉ đổi thang không giảm nhiều hơn R1 thô
::check all(D[s]["diffs"]["rank-OFF"]["lo"] > 0 for s in ("calib_val", "calib_test")) | Chỉ đổi thứ hạng không tăng có ý nghĩa
::check D["calib_test"]["diffs"]["R1_cal-OFF"]["lo"] > 0 and D["calib_val"]["diffs"]["R1_cal-OFF"]["lo"] > 0 | R1 hiệu chỉnh không hơn OFF
::check D["calib_test"]["diffs"]["R1_cal-OFF_cal"]["lo"] > 0 | Phần riêng của R1 không có ý nghĩa
::check 0.4 < D["calib_test"]["diffs"]["OFF_cal-OFF"]["delta"] / D["calib_test"]["diffs"]["R1_cal-OFF"]["delta"] < 0.6 | Không phải khoảng một nửa

## Kết luận và giới hạn
Ở trạng thái hiện tại, ảnh nghiêng đóng vai trò một nguồn thông tin phụ được ghép ở lớp đầu ra của giai đoạn 1, chỉ cho các
nghiên cứu có ảnh nghiêng, thông qua một chuyên gia riêng. Đóng góp này nhỏ nhưng đo được: trên nhóm PL của tập kiểm tra AP_pos(T)
tăng {{step3.D1.delta|sf4}}, và trên toàn tập, sau hiệu chỉnh theo nhóm, AUROC Dương tính tăng {{calib_test.diffs.R1_cal-OFF_cal.delta|sf4}}
so với OFF cùng được hiệu chỉnh. Ảnh nghiêng chưa phải là tính mới theo nghĩa ban đầu, vì mô-đun View Fusion trong giai đoạn 1
không vượt được mô hình tắt hợp nhất một cách có thể quy cho ảnh nghiêng.

Kết luận có bốn giới hạn. Thứ nhất, đóng góp riêng của ảnh nghiêng so với việc ghép thêm một mô hình bất kỳ chưa được xác lập
(D2 có khoảng tin cậy chứa 0). Thứ hai, mỗi nhánh mô hình giai đoạn 1 chỉ được huấn luyện một lần; nhiễu giữa các hạt giống chỉ được
đo cho chuyên gia L và ở ngân sách thử nghiệm nhỏ. Thứ ba, R1 hiện chưa được nối vào giai đoạn 2, nên các kết quả sinh báo cáo
không phản ánh đóng góp này. Thứ tư, phần hiệu chỉnh theo nhóm chỉ thay đổi cách chấm điểm gộp, không làm mô hình phân biệt bệnh
tốt hơn bên trong từng nhóm.
