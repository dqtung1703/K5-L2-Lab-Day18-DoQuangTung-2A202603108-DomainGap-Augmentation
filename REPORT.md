# Báo cáo Day 18

Mã số: 2A202603108
Link fork GitHub: https://github.com/dqtung1703/K5-L2-Lab-Day18-DoQuangTung-2A202603108-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân (Windows) · GPU NVIDIA GeForce RTX 3050 Laptop (device 0)

## 1. Dữ liệu và rà nhãn

Kết quả đối chiếu sau khi rà bằng mắt và chạy lệnh `python scripts/lab.py labels`:
- Tập `test_real` (24 ảnh): tổng cộng 106 `car` và 28 `person`; so với nhãn gán sẵn của YOLO26x đã **giữ nguyên 131, chỉnh 0, thêm 3, xóa 12** box.
- Tập `real_train` (30 ảnh): tổng cộng 137 `car` và 11 `person`; so với nhãn gán sẵn đã **giữ nguyên 146, chỉnh 2, thêm 0, xóa 29** box.

Các lỗi gán sẵn điển hình phát hiện được gồm: (1) ở tập `real_train`, model rất hay gán nhầm phần nắp capo của chính xe gắn camera thành `car` (như ở `r058.jpg` xóa 3 box, `r050.jpg`, `r064.jpg`, `r068.jpg` mỗi ảnh xóa 2 box); (2) ở tập `test_real`, model gán nhầm người đang đi xe đạp thành `person` (như ở `r014.jpg`, `r018.jpg`, `r019.jpg`, `r025.jpg`, `r029.jpg`, `r033.jpg`, `r034.jpg`) và gán nhầm `car` vào vật thể tối có hình dáng gần giống ô tô (như `r030.jpg`, `r031.jpg`, `r032.jpg`), đồng thời bỏ sót một số vật thể cần vẽ thêm ở `r011.jpg` (+1 box) và `r027.jpg` (+2 box). Trường hợp khó quyết định nhất là các xe đỗ nối đuôi ở xa bị che khuất một phần trong vùng tối (ví dụ ở `r027.jpg` và `r045.jpg`), cần phóng to kiểm tra xem phần nhìn thấy có đủ rõ và vượt ngưỡng 12×12 pixel hay không trước khi giữ hoặc bỏ.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 66.7

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 38.2 | 62.0 | 14.5 | 81.2 |
| synth_only | 30.3 | 42.6 | 18.0 | 97.0 |

Mô hình `synth_only` đạt 97.0 AP50 trên ảnh mô phỏng nhưng chỉ còn 30.3 AP50 trên ảnh thật, tạo ra domain gap rất lớn là 66.7 điểm (Recall chỉ đạt 26.9%). Quan sát ảnh `results/synth_only_misses.jpg`, ở ảnh `r028.jpg` mô hình bỏ sót gần như toàn bộ hàng xe đỗ ở xa trong vùng tối ngược sáng, bỏ sót cả chiếc xe trắng cỡ lớn bị cắt một phần ở mép phải và người đi bộ phía trước; ở ảnh `r020.jpg` mô hình cũng bỏ sót nhiều xe đỗ nhỏ bị che khuất hai bên ngã tư. Khác biệt lớn giữa ảnh thật và ảnh mô phỏng CARLA là ảnh thật có hiện tượng ngược sáng bầu trời mạnh, bóng râm cây/tòa nhà đậm, phản chiếu kính lái, mật độ xe đỗ san sát bị che khuất nhiều và người đi bộ nhỏ trong vùng tối; trong khi ảnh CARLA có ánh sáng đều, bề mặt sạch và vật thể tách biệt rõ hơn. Đáng chú ý, `real_only` có AP50 lớp `person` rất thấp (14.5) do tập `real_train` chỉ có 11 box `person`, thấp hơn cả `synth_only` (18.0).

## 3. Quá trình thử nghiệm

- **Lượt 1 (`thu1`) — Trộn 200 ảnh synthetic chưa lọc:** Giả thuyết là bổ sung 200 ảnh mô phỏng vào 30 ảnh thật (`real: 1`, `synth.count: 200`) sẽ bổ sung nhiều mẫu `person` và `car` giúp tăng AP50 trên ảnh thật. Kết quả AP50 thật tăng mạnh từ 38.2 lên **48.9** (+10.7 điểm; `car` tăng từ 62.0 lên 71.4, `person` tăng từ 14.5 lên 26.3). Quyết định: tiếp tục thử điều chỉnh số lượng và lọc ảnh synthetic ở `thu2`.
- **Lượt 2 (`thu2`) — Giảm xuống 100 ảnh synthetic đã lọc + lặp ảnh thật 3 lần:** Trong 448 ảnh `data/synth.csv` có 112 ảnh ban ngày trời quang (`night: 0`, `rain: 0`, `fog: 0`). Giả thuyết là lọc 100 ảnh ban ngày trời quang gần với ảnh thật và lặp `real: 3` (90 lượt ảnh thật) sẽ thu hẹp domain gap hơn `thu1`. Tuy nhiên AP50 thật đạt **46.9** (`car` 67.7, `person` 26.1), thấp hơn `thu1` 2.0 điểm do lặp 30 ảnh thật 3 lần không có augmentation khiến mô hình dễ overfit tập train nhỏ, còn 200 ảnh synth đa dạng điều kiện ánh sáng ở `thu1` giúp tổng quát hóa tốt hơn. Quyết định: giữ nền trộn `real: 1`, `synth.count: 200` từ `thu1` để thử augmentation đơn giản ở `thu3`.
- **Lượt 3 (`thu3`) — Chỉ dùng augmentation đơn giản:** Bật `fliplr: 0.5`, `hsv_h: 0.015`, `hsv_s: 0.5`, `hsv_v: 0.4`, `translate: 0.1`, `scale: 0.5` (không dùng phép nâng cao) với giả thuyết tăng đa dạng góc nhìn, ánh sáng và kích thước vật thể. Kết quả `person` tăng thêm từ 26.3 lên **27.5**, nhưng `car` giảm xuống 65.6 nên AP50 chung đạt **46.5**. Soát `results/thu3_batch.jpg` cho thấy box vẫn khớp sát vật thể, nhưng `scale: 0.5` làm một số ảnh bị thu nhỏ nhiều kèm viền xám rộng và 400 bước chưa đủ để mô hình hội tụ với biên độ biến đổi mạnh. Quyết định: giảm `scale`, tăng số bước và thử augmentation nâng cao ở `thu4`.
- **Lượt 4 (`thu4`) — Augmentation nâng cao (FDA + paste lên synth + mosaic):** Giả thuyết là chuyển phong cách màu `style: "fda"` cùng dán vật thể nhỏ (`paste_car: 3`, `paste_person: 2`, `copies: 1`, `apply_to: "synth"`) trên 150 ảnh synth kết hợp `mosaic: 0.5` và 800 bước sẽ giảm domain gap. Kết quả Recall tăng lên **55.2** (cao nhất tới lúc đó), nhưng AP50 thật chỉ đạt **45.6** (`car` 68.5, `person` 22.7). Khi soát ảnh `results/thu4_augmented.jpg`, phát hiện nguyên nhân trực tiếp: phép `fda` tạo ra **quầng sáng và vệt loang màu xanh/tím giả** rất nặng trên ảnh synthetic ban đêm và sương mù, làm nhiễu đặc trưng vật thể. Quyết định: loại bỏ hoàn toàn `fda` ở lượt tiếp theo.
- **Lượt 5 (`thu5`) — Tinh chỉnh tối ưu (dán vật thể nhỏ lên nền ảnh thật + mosaic + `imgsz: 640` + `freeze: 0`):** Dựa trên bài học từ `thu1`–`thu4`, giữ 200 ảnh synth đa dạng, bỏ `fda`, chuyển `paste_car: 2` và `paste_person: 3` (`copies: 2`) sang dán trực tiếp lên **nền ảnh thật** (`apply_to: "real"`) để bổ sung mạnh mẫu `person` và `car` nhỏ trên đúng nền đường thật, kết hợp `fliplr: 0.5`, `hsv_v: 0.3`, `scale: 0.25`, `mosaic: 0.4`, nâng `imgsz: 640`, mở khóa backbone (`freeze: 0`) và train 800 bước. Soát `results/thu5_augmented.jpg` và `results/thu5_batch.jpg` cho thấy vật thể dán nằm đúng phối cảnh mặt đường, không bị loang màu, và các box bám sát vật thể. Kết quả AP50 thật vọt lên **58.4** (`car` 75.7, `person` 41.1, Recall 61.9, Precision 78.3); trên `results/thu5_misses.jpg`, phần lớn xe lớn/nhỏ bị sót trước đó ở `r028.jpg`, `r020.jpg` và `r019.jpg` đều đã được phát hiện.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 38.2 | 62.0 | 14.5 | 50.0 | 72.0 | 81.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 30.3 | 42.6 | 18.0 | 26.9 | 81.8 | 97.0 |
| thu5 | 60+200+60 | 800 | 640 | 0 | 58.4 | 75.7 | 41.1 | 61.9 | 78.3 | 99.7 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 48.9 | 71.4 | 26.3 | 53.0 | 79.8 | 99.8 |
| thu2 | 90+100+0 | 400 | 480 | 10 | 46.9 | 67.7 | 26.1 | 53.0 | 73.2 | 99.7 |
| thu3 | 30+200+0 | 400 | 480 | 10 | 46.5 | 65.6 | 27.5 | 50.0 | 77.0 | 99.8 |
| thu4 | 90+150+150 | 800 | 480 | 10 | 45.6 | 68.5 | 22.7 | 55.2 | 74.0 | 100.0 |

Cấu hình được chọn là **`thu5`**, đạt **58.4 AP50** trên 24 ảnh thật, cải thiện **+20.2 điểm AP50** so với baseline `real_only` (38.2). Cả hai lớp đều tăng rõ rệt: `car` tăng +13.7 điểm (62.0 → 75.7) và `person` tăng +26.6 điểm (14.5 → 41.1), cùng Recall tăng từ 50.0 lên 61.9 và Precision từ 72.0 lên 78.3. Các yếu tố đóng góp hiệu quả nhất là trộn ảnh thật với 200 ảnh synthetic đa dạng, dán thêm vật thể cỡ nhỏ (`paste_car`, `paste_person`) lên nền ảnh thật mà không dùng FDA, kết hợp `mosaic` vừa phải, tăng độ phân giải `imgsz: 640` cho vật thể nhỏ và mở khóa backbone (`freeze: 0`) trong 800 bước.

**Giới hạn của bằng chứng:** Toàn bộ quá trình so sánh và chọn cấu hình đều thực hiện trên cùng một tập đánh giá rất nhỏ gồm 24 ảnh `test_real` (chỉ có 28 `person` và 106 `car`), đồng thời mỗi cấu hình mới chạy với một giá trị `seed = 0`. Việc tối ưu lặp lại trên cùng 24 ảnh có nguy cơ overfitting gián tiếp vào tập đánh giá này và chịu phương sai lấy mẫu cao (đặc biệt với lớp `person` ít mẫu), nên hiệu quả thực tế của `thu5` cần được kiểm chứng thêm trên tập chấm riêng độc lập của Coach.
