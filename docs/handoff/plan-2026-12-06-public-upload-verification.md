# Nghiệm thu upload công khai

Kế hoạch này tiếp nối [kế hoạch live inference đã duyệt](plan-2026-12-06-live-inference.md). Máy train chạy MobileNetV3-Small đã có trong repo để so sánh với guard pretrained. Dữ liệu MIMIC train, ca BRAX và bộ IRMA nhỏ giúp kiểm tra lỗi nhận nhầm ảnh chếch. IRMA thiếu nhóm bệnh nhân và được dùng cho kiểm tra chẩn đoán lỗi.

1. Viết test buộc cả hai lựa chọn guard từ chối báo cáo thiếu nhóm test, thiếu mẫu, vượt giới hạn chấp nhận nhầm hoặc vượt tỷ lệ bỏ sót. Báo cáo MobileNet phải khớp với SHA-256 của chính checkpoint.
2. Chạy bản thử MobileNet trên GPU bằng manifest riêng trên máy train. MIMIC cung cấp các góc hợp lệ và ảnh chếch đã có nhãn. COCO và dữ liệu X-quang ngoài ngực cung cấp ảnh âm, gồm ảnh vai dễ nhầm. Dùng validation để chọn ngưỡng.
3. Đánh giá cố định theo nhóm bệnh nhân hoặc nguồn ảnh. Dữ liệu IRMA và các ca thử đã quan sát dùng để phát hiện lỗi. Tập giữ riêng cần đủ bằng chứng cho từng nhóm AP, PA, lateral, ảnh chếch, ảnh thường và X-quang ngoài ngực.
4. Kiểm tra report đầu ra, ảnh xoay và sai ô, giới hạn ba lượt mỗi IP mỗi phút, trạng thái online/offline và dashboard qua tuyến triển khai thực tế. Chạy thử riêng một ảnh và cặp ảnh trên GPU trước khi mở upload. Chỉ mở khi các kết quả nghiệm thu trong kế hoạch live inference đã được xác minh.

Trong nghiệm thu đầu ra, tính độ bao phủ theo số câu khác nhau có nhận định đã qua bộ phân tích. Test hồi quy phải chứng minh một câu có nhiều nhận định được tính một lần và report dưới ngưỡng 75% vẫn bị chặn. Đo riêng độ bao phủ, yêu cầu xem lại và quyết định từ chối trên dữ liệu validation đã có quyền sử dụng.

Tách phạm vi của cụm chỉ sự không chắc chắn ở cuối mệnh đề. Cụm này có thể áp dụng cho một chủ ngữ ghép trong cùng mệnh đề. Test hồi quy giữ trạng thái phủ định của nhận định ở mệnh đề đứng trước.

PNG xám 16 bit cần ánh xạ dải sáng trước khi chuyển RGB. Test hồi quy kiểm tra thứ tự sáng tối qua một lần xoay 90°. Bắt đầu lại bước hiệu chỉnh ngưỡng và đánh giá holdout khi thay cách giải mã ảnh.

## Kết quả hiện tại

- Guard pretrained ở ngưỡng tạm 0,90 cho lọt 8/22 ảnh IRMA. Hai ảnh BRAX cùng một bệnh nhân đều bị chặn. Đây là kết quả kiểm tra lỗi.
- Test CPU cho báo cáo nghiệm thu, các guardrail và máy chủ GPU đều qua. Lint và kiểm tra quyền riêng tư cũng qua. Bộ test đầy đủ còn lỗi dung sai GradCache softmax tái hiện ở commit nền với cùng môi trường.
- Trình duyệt thấy đủ hai ô ảnh và nút gửi bị khóa trong trạng thái tạm dừng. Railway trả 422 cho ba request thiếu ảnh từ cùng IP, sau đó trả 429 kèm `Retry-After`. Funnel trả trạng thái paused và telemetry CPU, RAM, GPU qua kết nối xác thực. Dashboard yêu cầu đăng nhập.
- Trong thử nghiệm riêng trên máy train với ba ca đã vượt kiểm tra ảnh, một ca ở mỗi luồng một ảnh và hai ảnh trả đủ 14 findings. Hai ca còn lại ở mỗi luồng trả `report_rejected`. Các lượt mất khoảng 3,1–5,3 giây. Kết quả này kiểm tra đường chạy và đầu ra, chưa đủ để đo độ bao phủ report.
- Tải thử thành công một JPEG từ `tolgadincer/labeled-chest-xray-images` qua Kaggle CLI. Đây là bộ ảnh AP trẻ em từ Guangzhou, dùng được để kiểm tra thêm nhóm ảnh hợp lệ. Bộ này chưa cung cấp ca chếch cho holdout. [Bộ Kaggle](https://www.kaggle.com/datasets/tolgadincer/labeled-chest-xray-images) · [Mô tả góc chụp](https://pmc.ncbi.nlm.nih.gov/articles/PMC9033522/)
- Kiểm trên 16 PNG cổ tay 16 bit, trung vị tỷ lệ pixel trắng chuyển từ 94,2% xuống 0,5% sau khi ánh xạ dải sáng. Đã tăng phiên bản báo cáo hiệu chỉnh của cả hai guard. Dịch vụ chạy mã giải mã mới trong trạng thái paused.
- Tập BRAX có 350 bệnh nhân trong từng nhóm AP, PA và lateral. Trong phần khảo sát nguồn ảnh chếch, 1.178 header MIDRC-RICORD-1C và 450 header Stony Brook đọc được không có nhãn chếch. [BRAX](https://physionet.org/content/brax/1.1.0/) · [MIDRC-RICORD-1C](https://portal.imaging.datacommons.cancer.gov/collections/midrc_ricord_1c/) · [Stony Brook](https://portal.imaging.datacommons.cancer.gov/collections/covid_19_ny_sbu/)
- Với 12 ca validation đã qua kiểm tra ảnh, mỗi luồng trả báo cáo cho 2 ca. Sửa phạm vi phủ định của danh sách và thử thêm chỉ dẫn viết câu ngắn cho MedGemma chưa tăng số báo cáo được trả. Ngưỡng kiểm tra đầu ra vẫn là 75% số câu và các trường hợp yêu cầu xem lại tiếp tục bị từ chối.
- Bộ CDC NHANES II có 450 người tham gia, gồm 350 ảnh cột sống cổ và 100 ảnh cột sống thắt lưng. [Tài liệu CDC](https://wwwn.cdc.gov/Nchs/data/nhanes2/NH2_Xray.htm)
- MobileNet bản đầu bỏ sót 183/269 AP, 144/203 PA và 226/241 lateral trong tập test pilot. Sau khi hiệu chỉnh lại với bộ giải mã PNG đã sửa, phép thử ngoài trên BRAX bỏ sót lần lượt 321/350, 329/350 và 350/350. Checkpoint chặn cả 22 ảnh IRMA và ảnh cột sống của 450 người trong phép thử chẩn đoán lỗi.
- MobileNet lấy mẫu cân bằng ở ngưỡng 0,90 bỏ sót 4/160 AP, 5/160 PA và 7/160 lateral trên validation, nhưng nhận nhầm ảnh chếch của 4/5 bệnh nhân. Ngưỡng hiệu chỉnh trên validation chặn cả 5 bệnh nhân có ảnh chếch và làm số ảnh hợp lệ bỏ sót tăng lên lần lượt 123/160, 125/160 và 129/160. Giữ upload công khai ở trạng thái paused.
- Kiểm tra chẩn đoán lỗi guard pretrained ở ngưỡng 0,90 trên một mẫu BRAX cho thấy 59/64 AP vào đúng ô frontal, 64/64 PA vào đúng ô frontal và 63/64 lateral vào đúng ô lateral. Một ảnh AP được nhận nhầm vào ô lateral. Guard chặn cả 64 ảnh cột sống cổ trong phép thử này.
- Loại PadChest khỏi danh sách nguồn holdout ảnh chếch vì tác giả loại góc oblique khi xây dựng bộ dữ liệu. [Phương pháp chọn ảnh PadChest](https://arxiv.org/pdf/1901.07441#page=5)
- Bảng dữ liệu EDARib-CXR ghi 829 ảnh chếch và 369 ảnh thẳng từ tổng cộng 500 người. Nếu được duyệt quyền truy cập, cần xác nhận số người có ảnh chếch qua nhóm bệnh nhân trước khi chia tập. Nhóm tác giả nhận yêu cầu chia sẻ trực tiếp. CANDID-PTX chỉ chọn ảnh frontal nên không bổ sung nhóm chếch. [EDARib-CXR](https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/cvi2.12239) · [CANDID-PTX](https://pubs.rsna.org/doi/10.1148/ryai.2021210136)
- Kiểm tra trước và sau bản sửa phạm vi mệnh đề dùng cùng bản nháp từ MedGemma cho mỗi ca validation. Kết quả pass/reject không đổi ở tất cả các lượt, với 2/12 ca trả báo cáo ở mỗi luồng. Trong cả hai luồng, 9/12 ca có độ bao phủ dưới 75%.
