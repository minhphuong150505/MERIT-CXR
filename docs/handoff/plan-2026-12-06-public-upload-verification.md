# Nghiệm thu upload công khai

Kế hoạch này tiếp nối [kế hoạch live inference đã duyệt](plan-2026-12-06-live-inference.md). Máy train chạy MobileNetV3-Small đã có trong repo để so sánh với guard pretrained. Dữ liệu MIMIC train, ca BRAX và bộ IRMA nhỏ giúp kiểm tra lỗi nhận nhầm ảnh chếch. IRMA thiếu nhóm bệnh nhân và được dùng cho kiểm tra chẩn đoán lỗi.

1. Viết test buộc cả hai lựa chọn guard từ chối báo cáo thiếu nhóm test, thiếu mẫu, vượt giới hạn chấp nhận nhầm hoặc vượt tỷ lệ bỏ sót. Báo cáo MobileNet phải khớp với SHA-256 của chính checkpoint.
2. Chạy bản thử MobileNet trên GPU bằng manifest riêng trên máy train. MIMIC cung cấp các góc hợp lệ và ảnh chếch đã có nhãn. COCO và dữ liệu X-quang ngoài ngực cung cấp ảnh âm, gồm ảnh vai dễ nhầm. Dùng validation để chọn ngưỡng.
3. Đánh giá cố định theo nhóm bệnh nhân hoặc nguồn ảnh. Dữ liệu IRMA và các ca thử đã quan sát dùng để phát hiện lỗi. Tập giữ riêng cần đủ bằng chứng cho từng nhóm AP, PA, lateral, ảnh chếch, ảnh thường và X-quang ngoài ngực.
4. Kiểm tra report đầu ra, ảnh xoay và sai ô, giới hạn ba lượt mỗi IP mỗi phút, trạng thái online/offline và dashboard qua tuyến triển khai thực tế. Chạy thử riêng một ảnh và cặp ảnh trên GPU trước khi mở upload. Chỉ mở khi các kết quả nghiệm thu trong kế hoạch live inference đã được xác minh.

## Kết quả hiện tại

- Guard pretrained ở ngưỡng tạm 0,90 cho lọt 8/22 ảnh IRMA. Hai ảnh BRAX cùng một bệnh nhân đều bị chặn. Đây là kết quả kiểm tra lỗi.
- Test CPU cho báo cáo nghiệm thu, các guardrail và máy chủ GPU đều qua. Lint và kiểm tra quyền riêng tư cũng qua. Bộ test đầy đủ còn lỗi dung sai GradCache softmax tái hiện ở commit nền với cùng môi trường.
- Trình duyệt thấy đủ hai ô ảnh và nút gửi bị khóa trong trạng thái tạm dừng. Railway trả 422 cho ba request thiếu ảnh từ cùng IP, sau đó trả 429 kèm `Retry-After`. Funnel trả trạng thái paused và telemetry CPU, RAM, GPU qua kết nối xác thực. Dashboard yêu cầu đăng nhập.
- Trong thử nghiệm riêng trên máy train với ba ca đã vượt kiểm tra ảnh, một ca ở mỗi luồng một ảnh và hai ảnh trả đủ 14 findings. Hai ca còn lại ở mỗi luồng trả `report_rejected`. Các lượt mất khoảng 3,1–5,3 giây. Kết quả này kiểm tra đường chạy và đầu ra, chưa đủ để đo độ bao phủ report.
- Tải thử thành công một JPEG từ `tolgadincer/labeled-chest-xray-images` qua Kaggle CLI. Đây là bộ ảnh AP trẻ em từ Guangzhou, dùng được để kiểm tra thêm nhóm ảnh hợp lệ. Bộ này chưa cung cấp ca chếch cho holdout. [Bộ Kaggle](https://www.kaggle.com/datasets/tolgadincer/labeled-chest-xray-images) · [Mô tả góc chụp](https://pmc.ncbi.nlm.nih.gov/articles/PMC9033522/)
