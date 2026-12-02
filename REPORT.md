# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603329
Link fork GitHub: https://github.com/nnt7923/K5-L2L3-Lab-Day18-NgoNgocTruong-2A202603329-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU Tesla T4

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Nhãn gán sẵn của YOLO26x được rà từng ảnh theo quy tắc của lab. Với 24 ảnh `test_real`, lệnh `labels` báo giữ nguyên 119 box, chỉnh 8, thêm 15 và xóa 16 (còn 142 box). Với 30 ảnh `real_train`: giữ nguyên 143, chỉnh 3, thêm 18 và xóa 31 (còn 164 box).

Lỗi gặp nhiều nhất là model gán nắp capo của chính xe ghi hình thành `car`: một box rất rộng khoảng 266×31 pixel nằm sát đáy ảnh, lặp lại ở phần lớn ảnh train như r047, r050, r053, r061 và ở ảnh test r019, r030. Tôi xóa toàn bộ các box này vì đó không phải xe trên đường. Lỗi thứ hai là bỏ sót vật nhỏ ở xa hoặc bị che: ở r058 tôi thêm 4 người đứng gần lề, ở r031 và r034 thêm các xe nhỏ khoảng 15×12 pixel ở cuối đường. Ngoài ra có box `person` thừa hoặc quá nhỏ (r029, r033) bị xóa, và box người bị cắt mất đầu như ở r024 được kéo dài lên trên để sát phần nhìn thấy.

Trường hợp khó quyết định nhất là r075. Giữa hai xe đỗ bên phải có một vật hẹp khoảng 10×21 pixel mà model gán là `car`; phóng to thì thấy dáng đứng thẳng, hẹp và cao nên tôi đổi thành `person`. Cũng trong ảnh này, model gán `person` cho một bóng người rất nhỏ (8×18 pixel) ở xa, đứng sát vật dụng ven đường và mờ đến mức không chắc là người đi bộ hay người dắt xe; box này chỉ vừa chạm ngưỡng 12×12 nên tôi quyết định xóa.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 68.1

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 47.5 | 64.0 | 31.0 | 91.8 |
| synth_only | 27.4 | 38.0 | 16.8 | 95.5 |

Model chỉ học ảnh mô phỏng (`synth_only`) đạt 95.5 AP50 trên 24 ảnh mô phỏng nhưng chỉ còn 27.4 trên 24 ảnh thật, nên domain gap là 68.1 điểm. Recall trên ảnh thật chỉ 22.5% trong khi precision vẫn 76.2%: model ít khi đoán sai, nhưng bỏ qua phần lớn vật thể. Lớp `person` chịu thiệt nặng nhất (16.8 so với 31.0 của `real_only`). Trong `results/synth_only_misses.jpg`, ảnh r026 bị bỏ sót gần như toàn bộ dãy xe đỗ nhỏ xa dọc lề và chiếc xe trắng lớn bị cắt ở mép phải; ảnh r020 cũng sót các xe nhỏ ở xa, chỉ tìm được vài xe ở giữa đường. Khác biệt rõ nhất giữa hai miền: ảnh thật chụp qua kính chắn gió, có nắp capo và phản chiếu ở đáy khung, trời cháy sáng, nhiều xe nhỏ chen nhau và bị che một phần; ảnh CARLA sạch, sắc nét, ánh sáng đều, mỗi ảnh chỉ vài vật và vật thường lớn, rõ. Vì vậy model học từ simulator không quen với vật nhỏ, mờ và bị che trong ảnh thật.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Tôi giữ cố định `iterations` 400, `imgsz` 480, `freeze` 10, seed 0 và mỗi lượt chỉ đổi một yếu tố. Ảnh mô phỏng được lấy ngẫu nhiên trong toàn bộ 448 ảnh, không lọc theo ngày/đêm, mưa hay sương và không dùng `synth.exclude`.

thu1 (30 thật + 200 mô phỏng): giả thuyết là thêm ảnh mô phỏng giúp model thấy nhiều xe và người hơn. AP50 thật tăng từ 47.5 lên 49.9, nhưng `person` giảm nhẹ (30.5) và recall giảm còn 48.6. Quyết định: thử giảm lượng mô phỏng để ảnh thật không bị lấn át.

thu2 (30 thật + 100 mô phỏng): AP50 thật lên 52.7, car 69.7, person 35.6, recall 54.2, tốt nhất trong các lượt. Ít ảnh mô phỏng hơn lại tốt hơn, nên tôi dùng thu2 làm gốc cho các lượt augmentation.

thu3 (thu2 + `fliplr` 0.5, augmentation đơn giản): giả thuyết là lật ngang tăng đa dạng hướng xe và người. Kết quả giảm còn 48.1, chủ yếu do `person` tụt xuống 26.8; car gần như không đổi (69.5). `results/thu3_batch.jpg` cho thấy ảnh đã lật (chữ CARLA trên xe buýt bị ngược) và box vẫn khớp người, xe sau khi lật, nên mức giảm có lẽ không do nhãn sai mà do với 400 bước, thêm biến đổi làm model học chậm hơn. Quyết định: không giữ lật ngang.

thu4 (thu2 + `mosaic` 1.0, augmentation nâng cao): giả thuyết là ghép 4 ảnh tạo nhiều vật nhỏ giống ảnh thật. AP50 thật 49.9, car tăng nhẹ lên 70.0 nhưng person giảm còn 29.8. Trong `results/thu4_batch.jpg` các ảnh bị cắt ghép, nhiều vật bị cắt ở ranh giới ô ghép chỉ còn một dải hẹp ở mép nhưng vẫn mang box `car`, và các mảnh ảnh mô phỏng cùng một cảnh lặp lại nhiều lần; những ví dụ như vậy không giống người và xe trong ảnh thật. Quyết định: không giữ mosaic.

thu5 (thu2 + 1 bản sao đổi phong cách FDA cho 100 ảnh mô phỏng, nâng cao): giả thuyết là mượn phổ màu của ảnh train thật giúp thu hẹp gap. Kết quả tệ nhất, 43.8, person còn 23.3. `results/thu5_augmented.jpg` cho thấy ảnh sau FDA có các mảng màu tím, xanh và vệt sáng loang lổ, nhất là ở cảnh đêm và sương; vật vẫn đúng chỗ, box không lệch, nhưng ảnh không giống ảnh thật hơn mà còn tạo nhiễu mới. Quyết định: bỏ FDA.

Vì không augmentation nào giúp, tôi thử thêm hai hướng về tỉ lệ dữ liệu. thu6 (lặp ảnh thật 3 lần + 100 mô phỏng) đạt 49.2: person giữ 35.4 nhưng car giảm còn 63.0, có thể do lặp 30 ảnh dễ học thuộc. thu7 (30 thật + 50 mô phỏng) đạt 50.8, person cao nhất 36.7 nhưng car thấp hơn thu2. Chuỗi 50, 100, 200 ảnh mô phỏng cho 50.8, 52.7, 49.9, nên khoảng 100 ảnh là điểm cân bằng tốt nhất trong các lượt tôi chạy.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 47.5 | 64.0 | 31.0 | 53.5 | 73.8 | 91.8 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 27.4 | 38.0 | 16.8 | 22.5 | 76.2 | 95.5 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 52.7 | 69.7 | 35.6 | 54.2 | 74.0 | 100.0 |
| thu7 | 30+50+0 | 400 | 480 | 10 | 50.8 | 64.9 | 36.7 | 50.7 | 74.2 | 98.1 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 49.9 | 69.2 | 30.5 | 48.6 | 71.9 | 99.8 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 49.9 | 70.0 | 29.8 | 50.0 | 72.4 | 99.7 |
| thu6 | 90+100+0 | 400 | 480 | 10 | 49.2 | 63.0 | 35.4 | 53.5 | 72.4 | 98.1 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 48.1 | 69.5 | 26.8 | 54.2 | 73.3 | 99.7 |
| thu5 | 30+100+100 | 400 | 480 | 10 | 43.8 | 64.3 | 23.3 | 48.6 | 70.4 | 100.0 |

Cấu hình đã chọn: thu2

Tôi chọn `thu2` (30 ảnh thật + 100 ảnh mô phỏng, không augmentation). Cấu hình này đạt 52.7 AP50 trên 24 ảnh thật, cao hơn `real_only` 5.2 điểm (car +5.7, person +4.6), recall tăng từ 53.5 lên 54.2. Trộn vừa phải ảnh mô phỏng có ích, còn trộn quá nhiều (200) hoặc thêm augmentation (lật ngang, mosaic, FDA) đều làm điểm giảm so với thu2 trong thiết lập 400 bước này.

Giới hạn của bằng chứng: tôi vừa so vừa chọn cấu hình trên cùng 24 ảnh thật, nên con số 52.7 có thể lạc quan hơn thực tế vì cấu hình được chọn đúng là cấu hình may mắn nhất trên tập này. 24 ảnh rất ít, mỗi lượt chỉ chạy một seed, nên các mức chênh 2–3 điểm (ví dụ thu1, thu4, thu7) có thể chỉ do ngẫu nhiên trong việc chọn ảnh mô phỏng và huấn luyện. Để kết luận chắc hơn cần chạy lại các cấu hình chính với vài seed và đánh giá trên một tập ảnh thật riêng chưa dùng để chọn.
