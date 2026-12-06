# MERIT-CXR live inference qua Tailscale Funnel

**Trạng thái:** Kế hoạch được duyệt ngày 2026-12-06. Tài liệu này được lưu trước khi bắt đầu triển khai.

## Mục tiêu

Demo nhận một ảnh X-quang ngực chính diện bắt buộc và một ảnh nghiêng tùy chọn. Máy train kiểm tra ảnh, chạy MERIT-CXR và chỉ trả phần `FINDINGS` khi report qua kiểm chứng. Website tự bật upload khi model sẵn sàng và khóa upload khi máy train mất kết nối. Ca minh họa vẫn truy cập được.

Dashboard quản trị trên một project Vercel riêng tiếp tục hiển thị lưu lượng Railway trong lúc máy train tắt. Chỉ số phần cứng hiển thị cùng thời điểm lần đo gần nhất.

## Điều kiện trước khi triển khai

- Máy train đã được kiểm tra chỉ đọc qua SSH. Ubuntu 26.04 LTS, NVIDIA GeForce RTX 5060 Ti với khoảng 16 GB VRAM, khoảng 30 GiB RAM, có `systemd` và `tailscaled` đang chạy.
- Xác nhận môi trường CUDA/PyTorch, checkpoint Stage 1 OFF, lateral expert, trọng số R1 đã hiệu chỉnh, cutpoints dùng cho cues và adapter Stage 2 kèm visual projector. Đo tải thực tế trước khi bật upload công khai.
- Kiểm kê checkpoint MobileNetV3-Small và dữ liệu kiểm định được phép sử dụng. Nếu chưa có checkpoint phù hợp, huấn luyện và kiểm định trên máy train. Chọn ngưỡng trên tập validation, báo cáo hiệu năng trên tập giữ riêng và giữ dữ liệu credentialed trên máy train.
- Dùng frontend Next.js và API FastAPI hiện có. Cấu hình Redis trên private network của Railway, Funnel trên máy train và Vercel Authentication cho project dashboard. Đặt thông tin xác thực trong cấu hình riêng của từng dịch vụ.

## Thứ tự triển khai

### 1. Test trước code

Với mỗi nhóm hành vi, viết test, chạy để thấy lỗi mong đợi, rồi mới viết implementation. Dùng fixture tổng hợp, model giả lập và đồng hồ điều khiển được cho test CPU. Dùng Redis thật để kiểm tra tính nguyên tử khi nhiều lượt đến đồng thời và việc hết hạn quota. Kiểm tra GPU bằng ảnh được phép ở bước nghiệm thu.

### 2. Upload và input guardrail

- Tạo hai ô upload. Chính diện chấp nhận AP/PA. Ô nghiêng tùy chọn chấp nhận LL/LATERAL chuẩn. Khi có hai ảnh, người dùng xác nhận chúng thuộc cùng một lần chụp.
- Giới hạn PNG/JPEG tối đa 10 MB mỗi ảnh. Pillow kiểm tra kiểu file, giải mã và giới hạn số pixel. Áp dụng xoay EXIF và chuẩn hóa hướng đứng, giữ tỷ lệ và trái/phải giải phẫu. Khi hướng còn mơ hồ, yêu cầu người dùng xoay trên UI rồi kiểm tra lại. Sau khi chuẩn hóa, dùng resize và normalization theo từng encoder.
- Chạy MobileNetV3-Small trên CPU trước pipeline sinh report. Từ chối ảnh ngoài phạm vi, oblique, sai góc chụp, sai ô và ảnh có độ tin cậy thấp. Nếu ảnh nghiêng được gửi kèm nhưng bị từ chối, dừng cả lượt để người dùng thay hoặc bỏ ảnh nghiêng. Báo cáo tỷ lệ chấp nhận nhầm theo nhóm ảnh và tỷ lệ từ chối nhầm ảnh hợp lệ trước khi bật công khai.

### 3. Inference và output guardrail

- Một ảnh chính diện chạy Stage 1 OFF. Cặp đã qua kiểm tra chạy thêm lateral expert và kết hợp dự đoán ở đầu ra bằng R1. Stage 2 dùng 32 visual tokens từ ảnh chính diện và cues tương ứng. Nhãn trong bảng dùng argmax ba lớp; cutpoints chỉ phục vụ cues. Dữ liệu đầu vào của demo gồm ảnh upload, đầu ra Stage 1/R1 và nguồn cấu hình đã duyệt; thông tin lâm sàng và báo cáo trước đó của bệnh nhân không được truy xuất.
- Kiểm tra đúng 14 findings với các nhãn Negative, Positive và Uncertain. Dùng `SafetyPipeline` để đối chiếu nhận định trong bản nháp với tín hiệu Stage 1/R1. Khi bản nháp trống, mâu thuẫn nghiêm trọng hoặc độ bao phủ kiểm chứng quá thấp, trả trạng thái từ chối và lý do dành cho người dùng. Phản hồi chỉ chứa report đã kiểm chứng; log và kho dữ liệu vận hành chỉ giữ số liệu cần thiết, loại ảnh, tên file và văn bản report khỏi nội dung ghi lại.
- Đo VRAM đỉnh, thời gian nạp model và độ trễ end-to-end của cả hai luồng trên GPU thật. Service nhận tối đa một lượt inference đồng thời và hỗ trợ tạm dừng để giải phóng VRAM cho job train.

### 4. Kết nối và giới hạn tải

- Chạy FastAPI inference bằng `systemd`, tự khởi động theo máy và hồi phục khi lỗi. Funnel cung cấp HTTPS cho Railway gọi API bằng token phía server. Kiểm tra readiness sau khi nạp và chạy thử model. Cho UI hiện trạng thái đang khởi động, sẵn sàng hoặc mất kết nối.
- Railway áp dụng giới hạn Redis theo cửa sổ trượt 60 giây cho `POST /api/analyze`. Mỗi IP tối đa ba lượt, kể cả lượt gửi file sai. Một cặp ảnh tính là một lượt. Lượt thứ tư trả `429` và `Retry-After`. Xác nhận nguồn IP do Railway edge cung cấp trước khi bật giới hạn công khai. Polling trạng thái và ca minh họa nằm ngoài quota.

### 5. Dashboard quản trị

- Dùng một project Vercel riêng với Vercel Authentication. Dashboard hiển thị lưu lượng upload, độ trễ, lượt bị guardrail hoặc rate limit, trạng thái inference, CPU, RAM, GPU, VRAM và nhiệt độ GPU. Lấy chỉ số phần cứng từ `psutil` và NVIDIA NVML.
- Railway thu thập số liệu phần cứng qua endpoint xác thực trên Funnel, kết hợp với số liệu truy cập ở Railway. Redis giữ mẫu mới nhất và lịch sử tổng hợp 24 giờ. Dashboard cập nhật khoảng hai giây khi đang mở.
- Khi máy train tắt hoặc mất kết nối, dashboard đánh dấu **Offline**, hiển thị thời điểm đo phần cứng cuối và tiếp tục cập nhật lưu lượng Railway.

## Lệnh xác minh

Sau mỗi nhóm, chạy test mới tương ứng trước và sau khi viết implementation. Sau khi tích hợp, chạy từ thư mục gốc repo:

```bash
make check
(cd demo/api && python -m pytest && ruff check .)
(cd demo/web && pnpm lint && pnpm build)
git diff --check
```

Chạy lint và build cho dashboard theo cấu trúc project sau khi thêm vào repo. Trên máy train, dùng `nvidia-smi` để đối chiếu VRAM, `systemctl` để kiểm tra service và `tailscale funnel status` để xác nhận định tuyến. Kiểm tra qua website và dashboard bằng ảnh được phép, bao gồm tắt hoặc ngắt kết nối máy train và xác nhận khôi phục sau khi máy sẵn sàng trở lại.

## Kết quả nghiệm thu

| Tình huống | Kết quả cần đạt |
|---|---|
| Chính diện hợp lệ hoặc cặp chính diện và nghiêng hợp lệ | Chạy đúng OFF hoặc R1, trả đủ 14 findings. Chỉ hiển thị `FINDINGS` khi qua output guardrail. |
| Ảnh thường, oblique, sai ô hoặc chưa xác định được hướng | Hiện lỗi phù hợp và dừng trước khi chạy model sinh report. |
| Báo cáo thiếu bằng chứng hoặc mâu thuẫn nghiêm trọng | Trả trạng thái từ chối. Bản nháp không xuất hiện trong giao diện hoặc log. |
| Bốn lượt cùng IP trong 60 giây | Tối đa ba lượt qua rate limit. Lượt thứ tư trả `429` và thời gian chờ. |
| Reboot, tắt máy hoặc mất Funnel | Upload tự bật khi model sẵn sàng, tự tắt trong vòng 30 giây khi mất kết nối. Ca mẫu vẫn truy cập được. |
| Máy train mất kết nối khi dashboard đang mở | Dashboard tiếp tục cập nhật lưu lượng Railway và ghi thời điểm đo phần cứng cuối. |
| Kiểm tra quyền và tài nguyên | Vercel Authentication bảo vệ dashboard. GPU API yêu cầu token. Luồng một ảnh và hai ảnh chạy được trong tài nguyên và thời gian chờ đo trên máy thật. |

## Điều kiện hoãn bật upload công khai

Giữ chế độ ca minh họa nếu thiếu checkpoint hoặc dữ liệu kiểm định được phép, chưa xác nhận hiệu năng guardrail, model hết VRAM hoặc không chạy ổn định, nguồn IP chưa được xác minh hay kiểm tra xác thực thất bại. Ghi số liệu tổng hợp, lệnh đã chạy và kết quả theo cấu trúc báo cáo thực thi trong [hướng dẫn handoff](README.md).

## Kế hoạch huấn luyện MobileNetV3-Small

Checkpoint kiểm view chưa có. Các bước dưới đây là đề xuất để duyệt trước khi tạo manifest và chạy job train. Upload công khai vẫn đóng cho đến khi có kết quả kiểm định và thử nghiệm inference trên GPU.

### Dữ liệu và cách chia

| Nhóm nguồn | Nhãn trong manifest | Cách thu thập và kiểm tra |
|---|---|---|
| X-quang ngực chính diện | `AP`, `PA` | Đọc `ViewPosition` từ metadata MIMIC-CXR-JPG trên máy train. Kiểm mẫu theo AP di động, PA và nguồn ảnh. |
| X-quang ngực nghiêng chuẩn | `LL`, `LATERAL` | Kiểm lại nhãn hiếm và trường hợp mơ hồ. Chỉ đưa ảnh đã xác nhận là lateral chuẩn vào nhóm đạt. |
| X-quang ngực chéo | `OBLIQUE` | Dùng ảnh có góc chụp được xác nhận bằng metadata hoặc người duyệt được phân quyền. Xoay ảnh 2D chỉ tạo ví dụ sai hướng và không tạo được góc chụp oblique. |
| Ảnh thường | `NON_CXR` | Dùng nguồn có quyền sử dụng. Thêm ảnh xám, ảnh điện thoại, ảnh chụp màn hình và ảnh đồ vật dễ bị nhận nhầm. |
| X-quang ngoài vùng ngực | `OTHER_RADIOGRAPH` | Lấy từ nguồn được duyệt, có mẫu xương chi và mẫu dễ nhầm như vai hoặc cột sống. MURA là một ứng viên cho nhóm cơ xương, tùy điều kiện sử dụng. |

Manifest riêng có cột `path,view,group,split`. Giữ official splits của MIMIC khi phù hợp và chia các nguồn bổ sung theo bệnh nhân, bộ ảnh gốc hoặc nhóm gần trùng. Đề xuất tỷ lệ 70/15/15 cho tập bổ sung nếu số mẫu cho phép. Kiểm ảnh trùng hoặc gần trùng, khóa tập test trước khi train và dành một nguồn ngoài tập train để đo khả năng tổng quát hóa nếu dữ liệu đủ. Lưu ảnh, manifest, checkpoint và log riêng trên máy train. Chỉ đưa số đếm và chỉ số tổng hợp vào báo cáo.

### Huấn luyện và kiểm định

1. Kiểm kê số ảnh theo nhóm và nguồn. Chốt tiêu chí loại ảnh mơ hồ, ảnh nhiều khung hoặc ảnh chứa thông tin nhận dạng. Chuẩn hóa preprocessing đúng với service hiện có, gồm xử lý EXIF, giữ tỷ lệ, padding về 224×224 và không lật trái/phải.
2. Khởi tạo MobileNetV3-Small từ ImageNet, huấn luyện ba lớp `frontal/lateral/other`. Baseline của CLI dùng AdamW, learning rate `3e-4`, batch 32 và 8 epoch. So sánh lỗi theo nhóm để xác định có cần cân bằng lấy mẫu hoặc bổ sung hard negatives. Dùng các phép xoay 90/180/270 độ làm negative sai hướng sau khi chia nhóm; tách số đo ảnh xoay thật và ảnh xoay tổng hợp trong báo cáo.
3. Chọn ngưỡng nhận frontal và lateral trên validation. Sau khi khóa model và ngưỡng, chạy test một lần để đo chấp nhận nhầm từng nhóm ngoài phạm vi, nhầm giữa hai ô, tỷ lệ từ chối ảnh đúng theo AP/PA/lateral và độ trễ CPU. Báo cáo tử số, mẫu số và khoảng tin cậy cho từng nhóm. Đề xuất duyệt đích **≤1% chấp nhận nhầm** theo nhóm negative và **≤10% từ chối nhầm** cho từng nhóm ảnh đúng. Nếu mục tiêu ≤1% được áp dụng cho cận trên 95% một phía, một nhóm cần khoảng 300 mẫu độc lập khi quan sát 0 lỗi. Nhóm thiếu mẫu được báo là chưa đủ bằng chứng.
4. Sau khi duyệt kết quả, xuất `view-guard.pt`, báo cáo validation/holdout và thông tin phiên bản. Chạy các tình huống upload hợp lệ và bị chặn qua Funnel, kiểm tra ảnh màu, ảnh xám, ảnh xoay, từng góc và hai ô đặt nhầm. Chỉ sau khi hoàn tất mới gắn checkpoint vào service và bật upload.

```bash
python -m merit_cxr.training.view_guard \
  --manifest "$VIEW_MANIFEST" \
  --output "$VIEW_OUTPUT" \
  --device cuda --epochs 8 --batch-size 32
```

Nguồn tham khảo gồm [metadata MIMIC-CXR-JPG](https://physionet.org/content/mimic-cxr-jpg/2.1.0/), [MURA](https://stanfordmlgroup.github.io/competitions/mura/) và [MobileNetV3-Small trong Torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html).

## Báo cáo thực thi — 2026-12-06

- Dịch vụ GPU đã được cài với user systemd, bật tự khởi động lúc boot qua linger và truy cập bằng Funnel trên cổng HTTPS 8443. Readiness đang ở chế độ tạm dừng trong khi chờ checkpoint view guard. Kiểm tra stop/start của dịch vụ thay cho reboot cả máy.
- Preflight riêng trên RTX 5060 Ti bằng ảnh tổng hợp đã nạp Stage 1 OFF, R1 và Stage 2 thành công. Warm-up toàn pipeline mất 24,93 giây. Sau warm-up, một ảnh mất 3,24 giây và hai ảnh mất 3,27 giây. PyTorch báo VRAM dự trữ đỉnh 9.076 MiB. Số đo này là smoke test phần cứng, chưa đại diện cho dữ liệu thực hay độ trễ qua Funnel.
- Redis và API đã lên Railway. Bốn lượt liên tiếp từ cùng IP với header IP tự khai khác nhau trả lần lượt 422, 422, 422 và 429. Endpoint monitor từ chối request thiếu token.
- [Demo](https://merit-cxr.vercel.app/demo) và [dashboard](https://merit-cxr-monitor.vercel.app/monitor) đã lên Vercel. Browser test qua demo xác nhận hai ô upload, góc xoay gửi riêng, thông báo ảnh nghiêng sai và trạng thái offline tự cập nhật với API mô phỏng. Dashboard dùng Vercel Authentication. Khi dừng GPU service, telemetry chuyển Offline, giữ thời điểm đo cuối và tiếp tục trả lịch sử Railway.
- Test mới, API với Redis thật, build và lint frontend đều qua. `make check` còn một lỗi dung sai số học ở `test_gradcache_chunks_give_the_full_batch_gradient[softmax]`, tái hiện độc lập trên commit nền với cùng môi trường CPU.
- Huấn luyện và kiểm định MobileNetV3-Small theo phần kế hoạch phía trên, sau đó mới thử upload bằng ảnh hợp lệ qua Funnel và mở upload.

## Thử nghiệm guardrail với checkpoint có sẵn — 2026-12-06

BiomedCLIP kiểm tra loại ảnh, rồi CXR-View kiểm tra góc AP/PA/lateral trên CPU. Đã ghim revision của hai nguồn, tải trọng số về máy train và kiểm tra chế độ tải offline. Lệnh hiệu chỉnh và các biến cấu hình nằm trong [hướng dẫn GPU](../../demo/gpu/README.md). Ngưỡng được chọn từ validation. File hiệu chỉnh chỉ dùng được với đúng bộ trọng số và tokenizer đã đánh giá, và chỉ khi báo cáo holdout đạt đích.

- Với hai ngưỡng tạm cùng bằng 0,90, smoke test nhận đúng sáu mẫu chính diện và một mẫu lateral. Mẫu bàn tay, mẫu oblique, ảnh thường và ảnh trống đều bị chặn. Trung vị là 123 ms mỗi ảnh trên CPU với bốn luồng. Đây là nhóm mẫu để kiểm luồng, không dùng để chốt ngưỡng.
- Pilot cục bộ lấy tối đa một ảnh mỗi bệnh nhân theo từng nhóm từ tập validation của MIMIC. Kết quả ở ngưỡng tạm là AP 64/64 chính diện, PA 62/64 chính diện với hai ảnh bị phân loại lateral, và lateral 62/64 đúng với hai ảnh bị từ chối. CXR-View dùng MIMIC trong quá trình phát triển, vì vậy pilot này chỉ kiểm khả năng tích hợp và độ bao phủ ban đầu.
- Metadata cục bộ ghi nhận 7 ảnh có mã oblique rõ và không có ảnh nào trong validation chính thức. Cần bộ kiểm định độc lập, đặc biệt là oblique có nhãn, để ước lượng giới hạn chấp nhận nhầm đã đề xuất. Upload tiếp tục ở chế độ tạm dừng và chưa có file hiệu chỉnh đạt chuẩn.

Ảnh smoke test bên ngoài repo gồm [lateral của Mikael Häggström](https://commons.wikimedia.org/wiki/File:Normal_lateral_chest_radiograph_(X-ray).jpg), [X-quang bàn tay trên Wikimedia Commons](https://commons.wikimedia.org/wiki/File:X-ray_of_hand.jpg) và hình 1 của [Assi và Nazal, Polish Journal of Radiology, 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3529706/), dùng theo điều khoản nghiên cứu phi thương mại của bài.
