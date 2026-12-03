# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603207
Link fork GitHub: https://github.com/Duongbotroll/K5-L2-DAY18-NguyenThaiDuong-2A202603207-DomainGapAugmentation
Nơi train và thiết bị: Google Colab, GPU Tesla T4 (mọi lượt train trong bảng kết quả)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Theo lệnh `labels`, tập `test_real` (24 ảnh) sau khi rà còn 108 car và 23 person: giữ nguyên 131 box, chỉnh 0, thêm 0, xóa 12. Tập `real_train` (30 ảnh) còn 137 car và 14 person: giữ nguyên 146, chỉnh 1, thêm 4, xóa 30.

Lỗi gặp nhiều nhất của nhãn gán sẵn là box `car` đặt lên nắp capo của chính xe gắn camera ở đáy ảnh (ví dụ r019 và r030 ở tập test, r069 và phần lớn ảnh của tập train). Tôi xóa các box này ở cả hai tập vì đó không phải xe trong cảnh, và nhãn simulator cũng không gán xe gắn camera. Lỗi thứ hai là box `person` thừa: tôi xóa 9 box ở r011, r014, r018, r025, r027, r031, r033, r034 vì …(bạn viết lý do: người đi xe máy/xe đạp? cột? …).

Trường hợp khó: …(bạn viết 1–2 câu: tên ảnh, vật gì, vì sao khó, bạn quyết định thế nào. Ví dụ r053: xe tải/RV bị bụi cây che, gán hay không, box ra sao).

Một số vật rất nhỏ ở xa (r011, r018, r034, r057, r060, r065) có diện tích dưới 144 px² nên lab tự bỏ qua khi xuất nhãn.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 62.7

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 46.2 | 63.0 | 29.5 | 81.8 |
| synth_only | 32.8 | 38.4 | 27.1 | 95.5 |

Model chỉ học ảnh mô phỏng đạt 95.5 AP50 trên ảnh mô phỏng nhưng chỉ còn 32.8 trên ảnh thật, thấp hơn `real_only` 13.4 điểm dù được train trên 448 ảnh so với 30 ảnh. Recall trên ảnh thật chỉ 26.0% trong khi precision 81.0%, tức model ít báo sai nhưng bỏ sót rất nhiều.

Trong `results/synth_only_misses.jpg`, ở ảnh …(r028 / r020 / r015) model bỏ sót …(bạn tả: vật gì, nhỏ/xa hay to/gần, bị che…). Theo tôi nguyên nhân là …(bạn viết).

Khác biệt giữa ảnh thật và ảnh mô phỏng: …(bạn viết 1 câu, so `synth_only_batch.jpg` với ảnh thật: màu, ánh sáng, độ chi tiết của xe/người, thời tiết đêm/mưa trong CARLA…).

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Mọi lượt dùng 30 ảnh thật đã rà, 400 iterations, imgsz 480, freeze 10, seed 0. Mỗi lượt chỉ đổi một yếu tố so với lượt trước.

**thu1** (30 thật + 200 synth, không augmentation). Giả thuyết: thêm ảnh mô phỏng giúp model thấy nhiều xe và người hơn nên AP50 thật tăng. Kết quả: AP50 thật 55.2 (car 67.3, person 43.2), cao hơn `real_only` (46.2) 9.0 điểm. Quyết định: …(bạn viết: thử giảm synth để xem số lượng nào tốt hơn)

**thu2** (giảm synth còn 100). Giả thuyết: ít synth hơn thì ảnh thật chiếm tỉ lệ lớn hơn, model bớt bị kéo về domain mô phỏng. Kết quả: AP50 thật 52.9 (car 63.3, person 42.5), thấp hơn thu1 2.3 điểm nhưng vẫn hơn `real_only` 6.7 điểm. Quyết định: …(bạn viết)

**thu3** (thu2 + `fliplr: 0.5`, augmentation đơn giản). Giả thuyết: lật ngang giúp model không phụ thuộc vào hướng của xe và lề đường. Kết quả: AP50 thật 53.3, tăng 0.4 so với thu2 (car tăng 3.3 lên 66.6, person giảm 2.5 xuống 40.0). Trong `results/thu3_batch.jpg` …(bạn nhận xét: ảnh lật có đúng không, box còn khớp vật không).

**thu4** (thu3 + `mosaic: 1.0`, augmentation nâng cao). Giả thuyết: mosaic ghép 4 ảnh tạo nhiều vật nhỏ và bối cảnh trộn thật/mô phỏng, giúp phát hiện xe ở xa. Kết quả: AP50 thật 52.2, giảm 1.1 so với thu3, chủ yếu do person giảm 2.7 (40.0 xuống 37.3), car gần như giữ nguyên (67.1). Trong `results/thu4_batch.jpg` …(bạn nhận xét: vật có bị cắt mất ở mép ghép không, box có còn đúng không). Lượt này có 24 epoch nên 5 epoch cuối Ultralytics tắt mosaic (`close_mosaic`). Quyết định: …(bạn viết: bỏ mosaic, quay lại cấu hình thu3 để thử lọc synth)

**thu5** (thu3 nhưng chỉ lấy synth ban ngày, không mưa: `night: 0, rain: 0`, 100 trong 112 ảnh thỏa điều kiện). Giả thuyết: ảnh thật trong lab đều ban ngày, khô ráo, nên lọc bỏ ảnh đêm/mưa của CARLA sẽ giảm domain gap. Kết quả: AP50 thật 54.7, tăng 1.4 so với thu3, chủ yếu nhờ car tăng 3.3 (lên 69.9), recall cao nhất trong các lượt (55.7%). …(bạn viết 1 câu nhận xét / quyết định)

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 46.2 | 63.0 | 29.5 | 51.1 | 69.8 | 81.8 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 32.8 | 38.4 | 27.1 | 26.0 | 81.0 | 95.5 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 55.2 | 67.3 | 43.2 | 51.1 | 78.8 | 99.8 |
| thu5 | 30+100+0 | 400 | 480 | 10 | 54.7 | 69.9 | 39.4 | 55.7 | 77.7 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 53.3 | 66.6 | 40.0 | 53.4 | 76.1 | 98.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 52.9 | 63.3 | 42.5 | 51.9 | 79.1 | 100.0 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 52.2 | 67.1 | 37.3 | 51.1 | 70.5 | 99.8 |

Cấu hình đã chọn: **thu1** (30 ảnh thật + 200 ảnh synth, không augmentation), AP50 thật 55.2, cao hơn `real_only` 9.0 điểm (car +4.3, person +13.7).

Kết luận: …(bạn viết 1–2 câu: trộn synth có giúp không, số lượng nào tốt hơn, augmentation nào có ích).

Giới hạn của bằng chứng: tôi dùng cùng 24 ảnh thật (131 box, chỉ 23 person) để so và chọn cấu hình, nên chênh lệch vài điểm AP50 có thể chỉ do cách lấy mẫu hoặc độ ngẫu nhiên khi train, và việc chọn cấu hình tốt nhất trên chính tập này làm kết quả bị lạc quan. Mỗi cấu hình chỉ chạy một seed. Bằng chứng rõ nhất về độ nhiễu: cùng cấu hình `real_only`, lần chạy đầu trên CPU được 51.0 AP50 còn lần chạy lại trên GPU được 46.2, tức chỉ đổi thiết bị đã lệch 4.8 điểm, lớn hơn chênh lệch giữa thu1, thu5, thu3, thu2 và thu4 với nhau. Vì vậy thứ tự giữa các lượt trộn synth chưa chắc chắn; điều chắc chắn hơn là mọi lượt trộn synth đều cao hơn `real_only` từ 6.0 đến 9.0 điểm.
