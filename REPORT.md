# Báo cáo Day 18

Mã số: 2A202603270
Link fork GitHub: https://github.com/Tiny208/K5-L2B-Lab-Day18-HoangThuanThien-2A202603270-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân (macOS, Apple M1 GPU — `mps`)

## 1. Dữ liệu và rà nhãn

Sau khi rà từng ảnh bằng `offline/label_test.html` (24 ảnh `test_real`) và `offline/label_train.html` (30 ảnh `real_train`), lệnh `python scripts/lab.py labels` cho kết quả:

- **Tập `test_real` (24 ảnh):** tổng cộng **104 `car`, 32 `person`**. So với nhãn gán sẵn của YOLO26x: **giữ nguyên 126, chỉnh 7, thêm 3, xóa 10**.
- **Tập `real_train` (30 ảnh):** tổng cộng **134 `car`, 15 `person`**. So với nhãn gán sẵn của YOLO26x: **giữ nguyên 140, chỉnh 4, thêm 5, xóa 33**.

**Các lỗi gán nhãn chính đã phát hiện và xử lý:**
- **Gán thừa nắp ca-pô xe gắn camera ở mép dưới ảnh:** Ở tập train, YOLO26x liên tục gán nhầm phần đầu xe của chính camera (vùng `y ≈ 268–300`) thành 1–2 box `car` chồng lên nhau, điển hình tại `r060.jpg`, `r061.jpg`, `r062.jpg`, `r068.jpg` và `r030.jpg` (tập test). Đây là nguyên nhân chính khiến số box bị xóa ở tập train lên tới 33 box.
- **Box thừa, box chồng lấn hoặc quá nhỏ (< 12×12 px):** Tại `r028.jpg` và `r032.jpg`, model tạo nhiều box trùng lặp trên cùng một hàng xe đậu sát nhau hoặc bắt cả những vật rất nhỏ ở xa dưới ngưỡng `12×12` px.
- **Bỏ sót vật thể ở xa hoặc lệch khung:** Bổ sung thêm các xe bị bỏ sót tại `r016.jpg` và `r034.jpg`, đồng thời kéo lại viền box sát phần nhìn thấy cho các vật bị che một phần.

**Trường hợp khó quyết định:** Tại `r028.jpg` và `r011.jpg`, có những người đi bộ ở xa có chiều rộng chỉ khoảng 8–10 px nhưng chiều cao 24–26 px (diện tích ~200 px² > 144 px²). Do hình dáng người vẫn nhận diện rõ ràng và diện tích vượt chuẩn `12×12` px², mình quyết định giữ lại; ngược lại, các ô tô quá xa chỉ còn một vệt nhỏ dưới `12×12` px hoặc bị che gần hết sau xe khác thì loại bỏ để tránh gây nhiễu cho quá trình huấn luyện và đánh giá.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 59.4

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 57.5 | 66.8 | 48.2 | 79.7 |
| synth_only | 40.4 | 51.7 | 29.0 | 99.8 |

`synth_only` đạt **99.8 AP50** trên tập `test_synth` nhưng rơi mạnh xuống **40.4 AP50** trên `test_real` (**domain gap = 59.4 điểm AP50**), với Recall chỉ đạt 30.1% dù Precision khá cao (89.1%).

Quan sát ảnh `results/synth_only_misses.jpg`, model bỏ sót rất nhiều vật thể trên ảnh thật:
- Tại **`r011.jpg`**, model bỏ sót hoàn toàn chiếc xe tải thùng màu trắng (Penske) cỡ lớn ở giữa đường và toàn bộ 4 người đi bộ đứng dưới bóng cây bên phải.
- Tại **`r028.jpg`** và **`r020.jpg`**, model bỏ sót hàng loạt ô tô đậu thành hàng và các xe cỡ nhỏ ở xa bên lề đường, cũng như người đi bộ đang băng qua đường trong vùng tối.
- Tại **`r032.jpg`** và **`r015.jpg`**, model bỏ sót các xe đậu sát mép phải bị che khuất một phần và người đứng trên vỉa hè.

**Khác biệt cốt lõi giữa ảnh thật và ảnh mô phỏng (CARLA):** Ảnh thật từ camera hành trình có độ tương phản gắt (bầu trời cháy sáng trong khi vùng dưới tán cây rất tối), có ánh lóa phản chiếu trên kính chắn gió, mật độ xe đậu dày đặc, nhiều chủng loại xe thực tế (xe tải thùng, bán tải, SUV) và rất nhiều vật nhỏ/bị che khuất. Trong khi đó, ảnh CARLA có bề mặt trơn mịn, ánh sáng đồng đều, ít vật cản che khuất và chủ yếu gồm các mẫu xe/người 3D lặp lại, khiến model học trên CARLA không tổng quát được sang điều kiện ánh sáng và bố cục phức tạp của đường phố thật.

## 3. Quá trình thử nghiệm

Nhận thấy tập `real_train` chỉ có 15 mẫu `person` (rất ít so với 134 `car`) trong khi 448 ảnh synthetic trong `data/synth.csv` đều có ít nhất 1 `person` (gồm 224 ảnh ban ngày, trong đó 112 ảnh ban ngày trời quang `night=0, rain=0, fog=0`), mình thiết kế chuỗi 6 thử nghiệm thay đổi có kiểm soát từ trộn dữ liệu đến augmentation đơn giản và nâng cao:

1. **`exp1_mix_200` (Trộn ảnh thật + 200 ảnh synthetic chưa lọc):**
   - *Giả thuyết:* Lặp ảnh thật 2 lần (60 ảnh) và trộn thêm 200 ảnh synthetic sẽ bổ sung mạnh mẫu `person` và cải thiện AP50 so với `real_only`.
   - *Kết quả:* **AP50 thật = 63.6** (+6.1 so với `real_only`); đúng như dự đoán, `person` tăng vọt từ 48.2 lên 60.6, còn `car` giữ ở 66.6.
   - *Quyết định:* Giữ hướng trộn synthetic, nhưng cần lọc bỏ ảnh đêm/mưa/sương vì ảnh đường phố thật toàn là ban ngày trời quang.

2. **`exp2_mix_100_day` (Giảm còn 100 ảnh synthetic, lọc ban ngày trời quang `night=0, rain=0, fog=0`):**
   - *Giả thuyết:* Lọc bỏ ảnh đêm/mưa/sương, giảm synthetic từ 200 xuống 100 và tăng ảnh thật lên `real=3` (90 ảnh thật) sẽ tăng tỷ lệ miền thật và giảm nhiễu thời tiết.
   - *Kết quả:* **AP50 thật = 61.8** (`car` 65.6, `person` 58.1), nhưng Precision và Recall đều cải thiện nhẹ so với `exp1` (Recall 60.3 vs 59.6, Precision 72.6 vs 71.1). Việc giảm một nửa số ảnh synthetic khi chưa có augmentation làm giảm độ đa dạng mẫu `person`.
   - *Quyết định:* Giữ tỷ lệ cân bằng `90 thật + 100 synth ban ngày` làm nền sạch và đo riêng tác động của augmentation đơn giản.

3. **`exp3_simple_aug` (Chỉ dùng augmentation đơn giản online):**
   - *Giả thuyết:* Bật riêng các phép biến đổi cơ bản (`fliplr: 0.5`, `hsv_h: 0.015`, `hsv_s: 0.5`, `hsv_v: 0.4`, `translate: 0.1`, `scale: 0.4`) sẽ giúp model thích nghi tốt hơn với chênh lệch ánh sáng, bóng râm và kích thước vật thể nhỏ.
   - *Soát ảnh:* Kiểm tra `results/exp3_simple_aug_batch.jpg` cho thấy các box bám sát vật thể, màu sắc biến thiên tự nhiên; tuy nhiên phát hiện trong 100 ảnh synthetic ban ngày có nhiều khung hình chỉ chứa xe buýt CARLA lớn mà không có `car` (như `mix-s-03-0008.jpg`).
   - *Kết quả:* **AP50 thật nhảy vọt lên 70.9** (+13.4 so với `real_only`; `car` 70.3, `person` 71.6, Precision 76.8%).
   - *Quyết định:* Augmentation đơn giản cực kỳ hiệu quả; bước tiếp theo thử nghiệm augmentation nâng cao (chuyển phong cách FDA, dán vật thể nhỏ và Mosaic).

4. **`exp4_adv_paste_style` (Augmentation nâng cao: FDA + `paste_car/paste_person` + Mosaic):**
   - *Giả thuyết:* Dùng `style: "fda"` chuyển màu ảnh synthetic sang giống ảnh thật kết hợp dán thêm vật thể nhỏ (`paste_car: 3, paste_person: 2`, `copies: 1, apply_to: "synth"`) và `mosaic: 0.8` (600 bước) sẽ thu hẹp thêm domain gap.
   - *Soát ảnh:* Mở `results/exp4_adv_paste_style_augmented.jpg` phát hiện **FDA tạo hiệu ứng loang màu cầu vồng xanh/tím/vàng rất nặng** trên nền trời và mặt đường sáng của CARLA, làm sai lệch màu sắc vật thể. Đồng thời tạo bản sao trên tập synth làm tỷ lệ ảnh thật giảm xuống còn 90/290 (~31%).
   - *Kết quả:* **AP50 thật = 68.8** (`car` 70.3, `person` 67.2), giảm 2.1 điểm so với `exp3_simple_aug`.
   - *Quyết định:* Loại bỏ FDA; giữ các kỹ thuật sạch hơn và tập trung giải quyết lỗi bỏ sót vật nhỏ ở xa thấy trong `results/exp3_simple_aug_misses.jpg`.

5. **`exp5_clean_mosaic_640` (Bỏ FDA, lọc `min_car=1`, Mosaic sạch, `imgsz=640`, `freeze=5`, 800 bước):**
   - *Giả thuyết:* Lọc 60 ảnh synthetic ban ngày có `min_car: 1` (loại bỏ ảnh toàn xe buýt), tăng ảnh thật (`real: 4`), bật Mosaic sạch, nâng độ phân giải `imgsz: 640` và mở khóa một phần backbone (`freeze: 5`) sẽ cải thiện phát hiện vật nhỏ.
   - *Kết quả:* **AP50 thật = 69.4**; riêng lớp `car` tăng mạnh lên **75.2** và Precision chung đạt **89.2%**, nhưng lớp `person` tụt xuống **63.6** vì giảm `synth.count` xuống 60 làm thiếu mẫu `person` và `freeze: 5` ở 800 bước có dấu hiệu khớp mạnh vào tập train nhỏ.
   - *Quyết định:* Giữ `imgsz: 640` (giúp bắt vật nhỏ cực tốt) nhưng quay lại `freeze: 10` để tránh overfit backbone, giữ đủ 100 ảnh synthetic ban ngày như `exp3` và áp dụng dán vật thể (`paste_car`, `paste_person`, không FDA) trực tiếp lên **ảnh thật** để tăng mật độ `person` và `car` nhỏ ngay trên nền đường phố thật.

6. **`exp6_real_paste_640` (Kết hợp nền `exp3_simple_aug` + `paste_car=2, paste_person=2` lên ảnh thật + `imgsz=640`, `freeze=10`):**
   - *Giả thuyết:* Dán thêm 0–2 `person` và 1–2 `car` cỡ nhỏ lên bản sao ảnh thật (`copies: 1, apply_to: "real"`, không FDA) kết hợp độ phân giải `imgsz: 640` và giữ nguyên backbone pretrained (`freeze: 10`, 450 bước) sẽ tối đa hóa AP50 cho cả hai lớp mà vẫn tổng quát tốt.
   - *Soát ảnh:* Kiểm tra `results/exp6_real_paste_640_augmented.jpg` thấy các vật thể dán lên ảnh đường phố thật đặt đúng phối cảnh đường chân trời, không bị loang màu hay che lấp box gốc; `results/exp6_real_paste_640_misses.jpg` cho thấy số vật bị bỏ sót giảm rõ rệt ở `r020.jpg`, `r015.jpg` và `r032.jpg`.
   - *Kết quả:* **AP50 thật đạt 81.8** (`car` 82.6, `person` 80.9, Recall 72.8%, Precision 81.8%).

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 57.5 | 66.8 | 48.2 | 57.4 | 75.7 | 79.7 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 40.4 | 51.7 | 29.0 | 30.1 | 89.1 | 99.8 |
| exp6_real_paste_640 | 90+100+30 | 450 | 640 | 10 | 81.8 | 82.6 | 80.9 | 72.8 | 81.8 | 99.8 |
| exp3_simple_aug | 90+100+0 | 400 | 480 | 10 | 70.9 | 70.3 | 71.6 | 63.2 | 76.8 | 99.8 |
| exp5_clean_mosaic_640 | 120+60+0 | 800 | 640 | 5 | 69.4 | 75.2 | 63.6 | 61.0 | 89.2 | 100.0 |
| exp4_adv_paste_style | 90+100+100 | 600 | 480 | 10 | 68.8 | 70.3 | 67.2 | 62.5 | 75.9 | 100.0 |
| exp1_mix_200 | 60+200+0 | 400 | 480 | 10 | 63.6 | 66.6 | 60.6 | 59.6 | 71.1 | 97.8 |
| exp2_mix_100_day | 90+100+0 | 400 | 480 | 10 | 61.8 | 65.6 | 58.1 | 60.3 | 72.6 | 99.8 |

- **Cấu hình đã chọn:** `exp6_real_paste_640` (`experiments/exp6_real_paste_640.json`).
- **Mức cải thiện so với `real_only`:** tăng **+24.3 điểm AP50** trên ảnh thật (**81.8** so với **57.5**), trong đó `car` tăng **+15.8 điểm** (66.8 → 82.6) và `person` tăng **+32.7 điểm** (48.2 → 80.9); Recall tăng từ 57.4% lên 72.8% và Precision tăng từ 75.7% lên 81.8%.
- **Bài học rút ra:** Trộn ảnh synthetic đã lọc điều kiện tương đồng với miền thật, kết hợp augmentation đơn giản (lật ngang, HSV, thu phóng), dán vật thể nhỏ lên chính ảnh thật (không dùng FDA gây loang màu), tăng độ phân giải lên `640` và giữ `freeze: 10` giúp vừa thu hẹp domain gap hiệu quả vừa hạn chế overfit khi dữ liệu thật rất ít.
- **Giới hạn của bằng chứng:** Toàn bộ 6 thử nghiệm đều được so sánh và chọn lọc dựa trên cùng một tập **24 ảnh `test_real`** (chỉ gồm 104 `car` và 32 `person`). Do cỡ mẫu nhỏ, mỗi 1–2 dự đoán đúng/sai ở lớp `person` có thể làm AP50 dao động vài điểm, đồng thời việc lặp lại quyết định chọn siêu tham số trên cùng tập test này có nguy cơ gây **thiên lệch chọn mẫu (selection bias / data leakage gián tiếp)**. Ngoài ra, cấu hình đã chọn lọc bỏ ảnh synthetic ban đêm và mưa/sương để khớp với điều kiện ban ngày của `test_real`, nên hiệu năng có thể giảm nếu tập chấm riêng chứa nhiều cảnh đêm hoặc thời tiết xấu.
