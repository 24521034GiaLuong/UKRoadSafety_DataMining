# Danh sách biểu đồ Decision Tree — bước 11

Mô hình chính thức: Top 5/C13, entropy. Chỉ dùng kết quả thực nghiệm mới; không huấn luyện, không inference lại Test.

Màu lớp cố định: Slight `#2563eb`, Serious `#d97706`, Fatal `#dc2626`. PNG 300 DPI, nền trắng. EDA chỉ dùng Train.

Các số liệu trên hình được làm tròn để đọc; CSV/JSON nguồn giữ số liệu đầy đủ. Xác suất cây có trọng số lớp chưa hiệu chỉnh.

Test 2025 đã từng được sử dụng trong thực nghiệm cũ của dự án, không phải tập hoàn toàn chưa từng được xem xét.

| STT | Biểu đồ / đường dẫn | Phân loại | Đưa vào Word | Mục Notebook |
|---:|---|---|---|---|
| 1 | [Phân bố nhãn và năm trên Train](phanbonhanvanam.png) | Chính | Ưu tiên | 2. Chuẩn bị dữ liệu |
| 2 | [Tai nạn theo thời gian](phanbothoigian.png) | Bổ sung phục vụ bảo vệ | Tùy dung lượng | 2. Chuẩn bị dữ liệu |
| 3 | [Giới hạn tốc độ (mph) / Số phương tiện trên Train](tocdophuongtien.png) | Bổ sung phục vụ bảo vệ | Tùy dung lượng | 2. Chuẩn bị dữ liệu |
| 4 | [Loại đường / Ánh sáng trên Train](loaiduongvaanhsang.png) | Bổ sung phục vụ bảo vệ | Ưu tiên | 2. Chuẩn bị dữ liệu |
| 5 | [Thời tiết / Bề mặt đường trên Train](thoitietvabemat.png) | Bổ sung phục vụ bảo vệ | Tùy dung lượng | 2. Chuẩn bị dữ liệu |
| 6 | [MDI Top 13 / Top 10 / Top 5 của cây thăm dò](../mdithuoctinh.png) | Chính | Ưu tiên | 5. Tối ưu tham số |
| 7 | [Permutation Importance — cây thăm dò 13 thuộc tính](hoanvitheolop.png) | Chính | Ưu tiên | 5. Tối ưu tham số |
| 8 | [MDI — cây chính thức Top 5/C13, entropy](mdichinhthuc.png) | Chính | Ưu tiên | 8. Trực quan hóa |
| 9 | [Số lần sử dụng thuộc tính — cây chính thức](solanchia.png) | Bổ sung phục vụ bảo vệ | Tùy dung lượng | 8. Trực quan hóa |
| 10 | [So sánh ứng viên tốt nhất của ba tập thuộc tính](sosanhphuongan.png) | Chính | Ưu tiên | 5. Tối ưu tham số |
| 11 | [126 kết quả Validation: 42 cấu hình × 3 tập thuộc tính](sosanhcauhinh.png) | Chính | Ưu tiên | 5. Tối ưu tham số |
| 12 | [Ảnh hưởng Class Weight trong C01–C21](trongsolop.png) | Bổ sung phục vụ bảo vệ | Tùy dung lượng | 5. Tối ưu tham số |
| 13 | [Top 10 cấu hình theo Validation Macro F1](top10cauhinh.png) | Bổ sung phục vụ bảo vệ | Tùy dung lượng | 5. Tối ưu tham số |
| 14 | [Đánh giá cây chính thức Top 5/C13](accuracycot.png) | Chính | Ưu tiên | 7. Đánh giá Test |
| 15 | [Accuracy qua Train, Validation và Test](accuracyduong.png) | Bổ sung phục vụ bảo vệ | Tùy dung lượng | 7. Đánh giá Test |
| 16 | [Confusion Matrix — cây chính thức Top 5/C13](matrannhamlantrainvalidation.png) | Bổ sung phục vụ bảo vệ | Tùy dung lượng | 6. Đánh giá Validation |
| 17 | [Confusion Matrix — cây chính thức Top 5/C13](matrannhamlantest.png) | Chính | Ưu tiên | 7. Đánh giá Test |
| 18 | [Precision, Recall và F1 của từng nhãn](chisotheolop.png) | Chính | Ưu tiên | 7. Đánh giá Test |
| 19 | [Số lượng thực tế và dự đoán trên Test 2025](thuctevadudoan.png) | Chính | Ưu tiên | 7. Đánh giá Test |
| 20 | [Thực tế và dự đoán theo tháng — Test 2025](thuctevadudoantheothang.png) | Chính | Ưu tiên | 7. Đánh giá Test |
| 21 | [Fatal trên Test: cảnh báo sai và bỏ sót](phantichfatal.png) | Chính | Ưu tiên | 9. Nhận xét và phân tích Fatal |
| 22 | [Cây chính thức Top 5/C13 — mức 0 đến mức 3](cayquyetdinh.png) | Chính | Ưu tiên | 8. Trực quan hóa |
| 23 | [Phép chia gốc: speed_limit ≤ 35](nutgoc.png) | Chính | Ưu tiên | 8. Trực quan hóa |
| 24 | [Information Gain tại nút gốc](informationgain.png) | Chính | Ưu tiên | 8. Trực quan hóa |
| 25 | [Phân bố cấu trúc cây chính thức](phanbonut.png) | Bổ sung phục vụ bảo vệ | Tùy dung lượng | 8. Trực quan hóa |
| 26 | [Đường đi dự đoán Slight — collision_id=2021010287148  /  Thực tế: Slight](duongdislight.png) | Bổ sung phục vụ bảo vệ | Tùy dung lượng | 8. Trực quan hóa |
| 27 | [Đường đi dự đoán Serious — collision_id=2021010287155  /  Thực tế: Fatal](duongdiserious.png) | Bổ sung phục vụ bảo vệ | Tùy dung lượng | 8. Trực quan hóa |
| 28 | [Đường đi dự đoán Fatal — collision_id=2021010287341  /  Thực tế: Fatal](duongdifatal.png) | Bổ sung phục vụ bảo vệ | Ưu tiên | 8. Trực quan hóa |

**1. Phân bố nhãn và năm trên Train**

- Đường dẫn: [phanbonhanvanam.png](phanbonhanvanam.png). Ảnh mới bước 11.
- Nguồn: [data/processed/huanluyen.csv](../../../data/processed/huanluyen.csv).
- Mô hình / dữ liệu: EDA Train 2021–2023; không phải kết quả mô hình.
- Ý nghĩa: Nhận diện mất cân bằng và quy mô từng năm.
- Nhận xét chính: Slight chiếm 76.67%; Fatal chiếm 1.48%.
- Mức độ cần thiết: Chính trong Notebook; ưu tiên Word.
- Mục Notebook: **2. Chuẩn bị dữ liệu**.
- Kích thước: 3900 × 1650 pixel; DPI=299.999; SHA256=a634164c46de893edd8447f42e67ab01ae2163e7e023206a1af99a2fca28274c.

**2. Tai nạn theo thời gian**

- Đường dẫn: [phanbothoigian.png](phanbothoigian.png). Ảnh mới bước 11.
- Nguồn: [data/processed/huanluyen.csv](../../../data/processed/huanluyen.csv).
- Mô hình / dữ liệu: EDA Train 2021–2023; không phải kết quả mô hình.
- Ý nghĩa: Đối chiếu số lượng và cơ cấu nhãn theo tháng, giờ, ngày.
- Nhận xét chính: Số vụ và tỷ lệ Fatal trong từng nhóm là hai đại lượng khác nhau.
- Mức độ cần thiết: Bổ sung phục vụ bảo vệ; Word tùy dung lượng.
- Mục Notebook: **2. Chuẩn bị dữ liệu**.
- Kích thước: 5700 × 3000 pixel; DPI=299.999; SHA256=96526c6c4ab65b779950e65fc99026cca9c5f2de34034ebbf5455b6a52e8c667.

**3. Giới hạn tốc độ (mph) / Số phương tiện trên Train**

- Đường dẫn: [tocdophuongtien.png](tocdophuongtien.png). Ảnh mới bước 11.
- Nguồn: [data/processed/huanluyen.csv](../../../data/processed/huanluyen.csv).
- Mô hình / dữ liệu: EDA Train 2021–2023; không phải kết quả mô hình.
- Ý nghĩa: Phân biệt quy mô nhóm với tỷ lệ từng nhãn trong nhóm.
- Nhận xét chính: Nhóm hiếm được đánh dấu; không suy diễn tỷ lệ quan sát thành tác động nhân quả.
- Mức độ cần thiết: Bổ sung phục vụ bảo vệ; Word tùy dung lượng.
- Mục Notebook: **2. Chuẩn bị dữ liệu**.
- Kích thước: 5400 × 3000 pixel; DPI=299.999; SHA256=4a82d1785114c16e0873fe76b063b6e5bb4f37fcf61960ee0740ca05ba61d447.

**4. Loại đường / Ánh sáng trên Train**

- Đường dẫn: [loaiduongvaanhsang.png](loaiduongvaanhsang.png). Ảnh mới bước 11.
- Nguồn: [data/processed/huanluyen.csv](../../../data/processed/huanluyen.csv).
- Mô hình / dữ liệu: EDA Train 2021–2023; không phải kết quả mô hình.
- Ý nghĩa: Phân biệt quy mô nhóm với tỷ lệ từng nhãn trong nhóm.
- Nhận xét chính: Nhóm hiếm được đánh dấu; không suy diễn tỷ lệ quan sát thành tác động nhân quả.
- Mức độ cần thiết: Bổ sung phục vụ bảo vệ; ưu tiên Word.
- Mục Notebook: **2. Chuẩn bị dữ liệu**.
- Kích thước: 5400 × 3600 pixel; DPI=299.999; SHA256=ee660905173e7c4698068af6164f6aa3b03800fc9384057fb54fb5830ef5de9b.

**5. Thời tiết / Bề mặt đường trên Train**

- Đường dẫn: [thoitietvabemat.png](thoitietvabemat.png). Ảnh mới bước 11.
- Nguồn: [data/processed/huanluyen.csv](../../../data/processed/huanluyen.csv).
- Mô hình / dữ liệu: EDA Train 2021–2023; không phải kết quả mô hình.
- Ý nghĩa: Phân biệt quy mô nhóm với tỷ lệ từng nhãn trong nhóm.
- Nhận xét chính: Nhóm hiếm được đánh dấu; không suy diễn tỷ lệ quan sát thành tác động nhân quả.
- Mức độ cần thiết: Bổ sung phục vụ bảo vệ; Word tùy dung lượng.
- Mục Notebook: **2. Chuẩn bị dữ liệu**.
- Kích thước: 5400 × 3600 pixel; DPI=299.999; SHA256=65d8cf310b30fb4ed1756a72f3adad2012d5aeae13f58ded5cfe19d331a66d64.

**6. MDI Top 13 / Top 10 / Top 5 của cây thăm dò**

- Đường dẫn: [../mdithuoctinh.png](../mdithuoctinh.png). Tái sử dụng nguyên ảnh bước 5.
- Nguồn: [thucnghiemdecisiontree/metrics/mdimahoa.csv](../../metrics/mdimahoa.csv), [thucnghiemdecisiontree/metrics/mdithuoctinh.csv](../../metrics/mdithuoctinh.csv).
- Mô hình / dữ liệu: Cây thăm dò 13 thuộc tính, gini; Train.
- Ý nghĩa: Giải thích thứ hạng Feature Selection đã chốt.
- Nhận xét chính: Điểm Top 10/5 giữ nguyên MDI gốc, không chuẩn hóa lại.
- Mức độ cần thiết: Chính trong Notebook; ưu tiên Word.
- Mục Notebook: **5. Tối ưu tham số**.
- Kích thước: 6300 × 2400 pixel; DPI=299.999; SHA256=9b9b245d862fd7c68b4548d1ea79a4b50f64008fa3afa584eed2deeae31574f2.

**7. Permutation Importance — cây thăm dò 13 thuộc tính**

- Đường dẫn: [hoanvitheolop.png](hoanvitheolop.png). Ảnh mới bước 11.
- Nguồn: [thucnghiemdecisiontree/metrics/hoanvitunglan.csv](../../metrics/hoanvitunglan.csv), [thucnghiemdecisiontree/metrics/hoanvitonghop.csv](../../metrics/hoanvitonghop.csv).
- Mô hình / dữ liệu: Cây thăm dò, gini; Validation 2024, 10 lần/thuộc tính.
- Ý nghĩa: Đo thay đổi F1 từng lớp khi hoán vị nhóm trước OHE.
- Nhận xét chính: Giữ giá trị âm, mốc 0 và SD ddof=0; không phải importance của cây chính thức.
- Mức độ cần thiết: Chính trong Notebook; ưu tiên Word.
- Mục Notebook: **5. Tối ưu tham số**.
- Kích thước: 6600 × 2700 pixel; DPI=299.999; SHA256=5c9be564d25445c74640a546273af26f8eea1b567e1fe9cf8c6833e0f04356a0.

**8. MDI — cây chính thức Top 5/C13, entropy**

- Đường dẫn: [mdichinhthuc.png](mdichinhthuc.png). Ảnh mới bước 11.
- Nguồn: [thucnghiemdecisiontree/metrics/cautruccay/mdichinhthuc.csv](../../metrics/cautruccay/mdichinhthuc.csv).
- Mô hình / dữ liệu: Cây chính thức; Train.
- Ý nghĩa: Lượng giảm entropy có trọng số tổng hợp theo đặc trưng.
- Nhận xét chính: speed_limit có MDI cao nhất; light_Unknown không được dùng để chia.
- Mức độ cần thiết: Chính trong Notebook; ưu tiên Word.
- Mục Notebook: **8. Trực quan hóa**.
- Kích thước: 5700 × 2700 pixel; DPI=299.999; SHA256=6de0459a6073260d7b5da0a2966436d1db43c60251800e5d9d604c4b48a5e742.

**9. Số lần sử dụng thuộc tính — cây chính thức**

- Đường dẫn: [solanchia.png](solanchia.png). Ảnh mới bước 11.
- Nguồn: [thucnghiemdecisiontree/metrics/cautruccay/mdichinhthuc.csv](../../metrics/cautruccay/mdichinhthuc.csv).
- Mô hình / dữ liệu: Cây chính thức; Train.
- Ý nghĩa: Phân biệt tần suất sử dụng với lượng giảm impurity.
- Nhận xét chính: hour xuất hiện ở 329 nút nhưng không có MDI cao nhất.
- Mức độ cần thiết: Bổ sung phục vụ bảo vệ; Word tùy dung lượng.
- Mục Notebook: **8. Trực quan hóa**.
- Kích thước: 3000 × 1650 pixel; DPI=299.999; SHA256=067323b0dce179649eb3a694ec9b2674b7637ed133b13ae418335d3703adc3a6.

**10. So sánh ứng viên tốt nhất của ba tập thuộc tính**

- Đường dẫn: [sosanhphuongan.png](sosanhphuongan.png). Ảnh mới bước 11.
- Nguồn: [thucnghiemdecisiontree/metrics/huanluyen/ketquathucnghiem.csv](../../metrics/huanluyen/ketquathucnghiem.csv), [thucnghiemdecisiontree/metrics/huanluyen/sosanhphuongan.csv](../../metrics/huanluyen/sosanhphuongan.csv).
- Mô hình / dữ liệu: Ba ứng viên bước 7; Validation.
- Ý nghĩa: Đối chiếu chỉ số tổng thể và Fatal.
- Nhận xét chính: Top 5/C13 được chọn bằng Macro F1; Fatal Recall không cao nhất.
- Mức độ cần thiết: Chính trong Notebook; ưu tiên Word.
- Mục Notebook: **5. Tối ưu tham số**.
- Kích thước: 4500 × 1800 pixel; DPI=299.999; SHA256=14dc50a6d089b44325524f95f246df5e8aa146880f0196c5a87844fe4a0906ec.

**11. 126 kết quả Validation: 42 cấu hình × 3 tập thuộc tính**

- Đường dẫn: [sosanhcauhinh.png](sosanhcauhinh.png). Ảnh mới bước 11.
- Nguồn: [thucnghiemdecisiontree/metrics/huanluyen/ketquathucnghiem.csv](../../metrics/huanluyen/ketquathucnghiem.csv), [thucnghiemdecisiontree/metrics/huanluyen/sosanhphuongan.csv](../../metrics/huanluyen/sosanhphuongan.csv).
- Mô hình / dữ liệu: 126 ứng viên bước 7; Validation.
- Ý nghĩa: Theo dõi từng cấu hình rời rạc và ứng viên tốt nhất.
- Nhận xét chính: Dấu sao là ứng viên tốt nhất mỗi tập; C13/Top 5 được chọn.
- Mức độ cần thiết: Chính trong Notebook; ưu tiên Word.
- Mục Notebook: **5. Tối ưu tham số**.
- Kích thước: 5100 × 1800 pixel; DPI=299.999; SHA256=5d6b7e6adca0280b84fa02f43e18fc19bfb00f7e1c02c17226a6c49d68360b5c.

**12. Ảnh hưởng Class Weight trong C01–C21**

- Đường dẫn: [trongsolop.png](trongsolop.png). Ảnh mới bước 11.
- Nguồn: [thucnghiemdecisiontree/metrics/huanluyen/ketquathucnghiem.csv](../../metrics/huanluyen/ketquathucnghiem.csv), [thucnghiemdecisiontree/metrics/huanluyen/sosanhphuongan.csv](../../metrics/huanluyen/sosanhphuongan.csv).
- Mô hình / dữ liệu: C01–C21, ba tập thuộc tính; Validation.
- Ý nghĩa: So sánh trọng số khi các tham số cấu trúc tham chiếu được giữ nguyên.
- Nhận xét chính: Entropy và log_loss trùng kết quả trong các cặp tương ứng; tăng trọng số Fatal không bảo đảm tăng Macro F1.
- Mức độ cần thiết: Bổ sung phục vụ bảo vệ; Word tùy dung lượng.
- Mục Notebook: **5. Tối ưu tham số**.
- Kích thước: 5400 × 3900 pixel; DPI=299.999; SHA256=2a1701d5c5703a4e831a5d60d9cd97fbb600b4061cd03377dbdc9451df401a66.

**13. Top 10 cấu hình theo Validation Macro F1**

- Đường dẫn: [top10cauhinh.png](top10cauhinh.png). Ảnh mới bước 11.
- Nguồn: [thucnghiemdecisiontree/metrics/huanluyen/ketquathucnghiem.csv](../../metrics/huanluyen/ketquathucnghiem.csv), [thucnghiemdecisiontree/metrics/huanluyen/sosanhphuongan.csv](../../metrics/huanluyen/sosanhphuongan.csv), [thucnghiemdecisiontree/metrics/huanluyen/top10tongthe.csv](../../metrics/huanluyen/top10tongthe.csv).
- Mô hình / dữ liệu: Ứng viên bước 7; Validation.
- Ý nghĩa: Giữ thứ tự phá hòa đã chốt.
- Nhận xét chính: C13/Top 5 đứng trước C20/Top 5 khi bằng điểm.
- Mức độ cần thiết: Bổ sung phục vụ bảo vệ; Word tùy dung lượng.
- Mục Notebook: **5. Tối ưu tham số**.
- Kích thước: 3600 × 2100 pixel; DPI=299.999; SHA256=a9e2a7508e7d6d3bb5565e858685635b37af16b64ff6cd6dcb21eb53880565d8.

**14. Đánh giá cây chính thức Top 5/C13**

- Đường dẫn: [accuracycot.png](accuracycot.png). Ảnh mới bước 11.
- Nguồn: [thucnghiemdecisiontree/metrics/danhgia/tonghopchiso.csv](../../metrics/danhgia/tonghopchiso.csv).
- Mô hình / dữ liệu: Cây chính thức; Train/Validation/Test.
- Ý nghĩa: So sánh Accuracy và F1 trên ba tập thời gian.
- Nhận xét chính: Weighted F1 cao hơn Macro F1; không thay thế phân tích Fatal.
- Mức độ cần thiết: Chính trong Notebook; ưu tiên Word.
- Mục Notebook: **7. Đánh giá Test**.
- Kích thước: 3900 × 1650 pixel; DPI=299.999; SHA256=eb4999066ffdf60da65b7a7f6e183d976ab2897aca45db005f1be01f0a97891c.

**15. Accuracy qua Train, Validation và Test**

- Đường dẫn: [accuracyduong.png](accuracyduong.png). Ảnh mới bước 11.
- Nguồn: [thucnghiemdecisiontree/metrics/danhgia/tonghopchiso.csv](../../metrics/danhgia/tonghopchiso.csv).
- Mô hình / dữ liệu: Cây chính thức; Train/Validation/Test.
- Ý nghĩa: Dạng đường theo yêu cầu, bổ sung cho dạng cột.
- Nhận xét chính: Accuracy giảm từ Train sang Test; không suy ra nguyên nhân chỉ từ đường nối.
- Mức độ cần thiết: Bổ sung phục vụ bảo vệ; Word tùy dung lượng.
- Mục Notebook: **7. Đánh giá Test**.
- Kích thước: 2700 × 1500 pixel; DPI=299.999; SHA256=be462603317eb5ee751d7b965e629587efd67ccf8bf5d11042356923ed8f408b.

**16. Confusion Matrix — cây chính thức Top 5/C13**

- Đường dẫn: [matrannhamlantrainvalidation.png](matrannhamlantrainvalidation.png). Ảnh mới bước 11.
- Nguồn: [thucnghiemdecisiontree/metrics/danhgia/matrannhamlan.csv](../../metrics/danhgia/matrannhamlan.csv), [thucnghiemdecisiontree/metrics/danhgia/matrannhamlanchuanhoa.csv](../../metrics/danhgia/matrannhamlanchuanhoa.csv).
- Mô hình / dữ liệu: Cây chính thức; train/validation.
- Ý nghĩa: Mỗi ô ghi số lượng và tỷ lệ chuẩn hóa theo hàng.
- Nhận xét chính: Fatal thường bị nhầm thành Serious; màu nền biểu diễn tỷ lệ trong hàng.
- Mức độ cần thiết: Bổ sung phục vụ bảo vệ; Word tùy dung lượng.
- Mục Notebook: **6. Đánh giá Validation**.
- Kích thước: 4200 × 1950 pixel; DPI=299.999; SHA256=2e19a393691095c1fe418cc685f3548dfdb7bfc10d837e8dc3f6a0d87a01edd9.

**17. Confusion Matrix — cây chính thức Top 5/C13**

- Đường dẫn: [matrannhamlantest.png](matrannhamlantest.png). Ảnh mới bước 11.
- Nguồn: [thucnghiemdecisiontree/metrics/danhgia/matrannhamlan.csv](../../metrics/danhgia/matrannhamlan.csv), [thucnghiemdecisiontree/metrics/danhgia/matrannhamlanchuanhoa.csv](../../metrics/danhgia/matrannhamlanchuanhoa.csv).
- Mô hình / dữ liệu: Cây chính thức; test.
- Ý nghĩa: Mỗi ô ghi số lượng và tỷ lệ chuẩn hóa theo hàng.
- Nhận xét chính: Fatal thường bị nhầm thành Serious; màu nền biểu diễn tỷ lệ trong hàng.
- Mức độ cần thiết: Chính trong Notebook; ưu tiên Word.
- Mục Notebook: **7. Đánh giá Test**.
- Kích thước: 2100 × 1950 pixel; DPI=299.999; SHA256=c3fbf25f9c95af6f2f909854fe75ed28b9afdde42f755179b699ee26215fd45c.

**18. Precision, Recall và F1 của từng nhãn**

- Đường dẫn: [chisotheolop.png](chisotheolop.png). Ảnh mới bước 11.
- Nguồn: [thucnghiemdecisiontree/metrics/danhgia/chisotheolop.csv](../../metrics/danhgia/chisotheolop.csv).
- Mô hình / dữ liệu: Cây chính thức; Train/Validation/Test.
- Ý nghĩa: Đánh giá riêng từng lớp, không che khuất Fatal bởi trung bình có trọng số.
- Nhận xét chính: Fatal có Precision và Recall thấp trên cả ba tập.
- Mức độ cần thiết: Chính trong Notebook; ưu tiên Word.
- Mục Notebook: **7. Đánh giá Test**.
- Kích thước: 5100 × 1800 pixel; DPI=299.999; SHA256=76d6a00869c8433f269212cd0003afd2f2651638873b242d3c770abd9bf41725.

**19. Số lượng thực tế và dự đoán trên Test 2025**

- Đường dẫn: [thuctevadudoan.png](thuctevadudoan.png). Ảnh mới bước 11.
- Nguồn: [thucnghiemdecisiontree/metrics/danhgia/thuctevadudoan.csv](../../metrics/danhgia/thuctevadudoan.csv), [thucnghiemdecisiontree/metrics/danhgia/dudoantest.csv](../../metrics/danhgia/dudoantest.csv).
- Mô hình / dữ liệu: Cây chính thức; Test 2025.
- Ý nghĩa: So sánh phân bố nhãn thật và nhãn dự đoán.
- Nhận xét chính: Dự đoán thừa Serious/Fatal và thiếu Slight; tổng lượng không phản ánh số mẫu đúng.
- Mức độ cần thiết: Chính trong Notebook; ưu tiên Word.
- Mục Notebook: **7. Đánh giá Test**.
- Kích thước: 3300 × 1800 pixel; DPI=299.999; SHA256=7b5831ba9d90212a16eda22c2ef6888b94853062cecb63f2c17a14d34be015a2.

**20. Thực tế và dự đoán theo tháng — Test 2025**

- Đường dẫn: [thuctevadudoantheothang.png](thuctevadudoantheothang.png). Ảnh mới bước 11.
- Nguồn: [thucnghiemdecisiontree/metrics/danhgia/thuctevadudoantheothang.csv](../../metrics/danhgia/thuctevadudoantheothang.csv), [thucnghiemdecisiontree/metrics/danhgia/dudoantest.csv](../../metrics/danhgia/dudoantest.csv).
- Mô hình / dữ liệu: Cây chính thức; Test 2025.
- Ý nghĩa: Đối chiếu ba nhãn trên thang Y riêng cho từng lớp.
- Nhận xét chính: Cả 12 tháng đều dự đoán Fatal nhiều hơn số Fatal thực tế.
- Mức độ cần thiết: Chính trong Notebook; ưu tiên Word.
- Mục Notebook: **7. Đánh giá Test**.
- Kích thước: 3600 × 3300 pixel; DPI=299.999; SHA256=8f4818a51f83c6018d39845dab4b6ae215a38222b62dea5827ea1e8df372b936.

**21. Fatal trên Test: cảnh báo sai và bỏ sót**

- Đường dẫn: [phantichfatal.png](phantichfatal.png). Ảnh mới bước 11.
- Nguồn: [thucnghiemdecisiontree/metrics/danhgia/phantichfatal.csv](../../metrics/danhgia/phantichfatal.csv).
- Mô hình / dữ liệu: Cây chính thức; Test 2025.
- Ý nghĩa: Phân biệt TP/FP/FN và mẫu số Precision/Recall.
- Nhận xét chính: Bỏ sót 1,244/1,453 Fatal (85.62%); không thay đổi mô hình sau Test.
- Mức độ cần thiết: Chính trong Notebook; ưu tiên Word.
- Mục Notebook: **9. Nhận xét và phân tích Fatal**.
- Kích thước: 4800 × 2100 pixel; DPI=299.999; SHA256=25570ebaa1e02647e93ac5d65332491b1a473eeb4dd420e4f4411ea081e6f2a9.

**22. Cây chính thức Top 5/C13 — mức 0 đến mức 3**

- Đường dẫn: [cayquyetdinh.png](cayquyetdinh.png). Ảnh mới bước 11.
- Nguồn: [thucnghiemdecisiontree/metrics/cautruccay/danhsachnut.csv](../../metrics/cautruccay/danhsachnut.csv).
- Mô hình / dữ liệu: Cây chính thức, entropy; Train.
- Ý nghĩa: Hiển thị 15 nút đầu, thuộc tính/ngưỡng và phân bố có trọng số.
- Nhận xét chính: Các nút mức 3 được rút gọn khi hiển thị, không phải lá thực tế.
- Mức độ cần thiết: Chính trong Notebook; ưu tiên Word.
- Mục Notebook: **8. Trực quan hóa**.
- Kích thước: 7800 × 4200 pixel; DPI=299.999; SHA256=5aed7c34e5336d323a131cbb96026a23e33a47d5cfc03ad439c6a0d9a439d333.

**23. Phép chia gốc: speed_limit ≤ 35**

- Đường dẫn: [nutgoc.png](nutgoc.png). Ảnh mới bước 11.
- Nguồn: [thucnghiemdecisiontree/metrics/cautruccay/thongtincay.json](../../metrics/cautruccay/thongtincay.json), [thucnghiemdecisiontree/metrics/cautruccay/danhsachnut.csv](../../metrics/cautruccay/danhsachnut.csv).
- Mô hình / dữ liệu: Cây chính thức, entropy; Train.
- Ý nghĩa: Tái dựng Shannon Entropy bằng trọng số lớp 1:3:15.
- Nhận xét chính: Trung bình entropy hai con có trọng số thấp hơn entropy gốc.
- Mức độ cần thiết: Chính trong Notebook; ưu tiên Word.
- Mục Notebook: **8. Trực quan hóa**.
- Kích thước: 3900 × 2400 pixel; DPI=299.999; SHA256=8b96e79a9b1563788fb3383615ba5685ce0bc8260361e40a7d142b64aac479d2.

**24. Information Gain tại nút gốc**

- Đường dẫn: [informationgain.png](informationgain.png). Ảnh mới bước 11.
- Nguồn: [thucnghiemdecisiontree/metrics/cautruccay/ungviennutgoc.csv](../../metrics/cautruccay/ungviennutgoc.csv), [thucnghiemdecisiontree/metrics/cautruccay/tonghopungvien.csv](../../metrics/cautruccay/tonghopungvien.csv).
- Mô hình / dữ liệu: Cây chính thức; Train tại gốc.
- Ý nghĩa: Đối chiếu ngưỡng chọn với các ứng viên tái dựng.
- Nhận xét chính: speed_limit ≤ 35 xếp hạng 1 trong các ngưỡng hợp lệ.
- Mức độ cần thiết: Chính trong Notebook; ưu tiên Word.
- Mục Notebook: **8. Trực quan hóa**.
- Kích thước: 7500 × 3000 pixel; DPI=299.999; SHA256=ce56e4c3bea8deec280a15da0c0a5f59a12ade37a21db135a152b73c7936b00e.

**25. Phân bố cấu trúc cây chính thức**

- Đường dẫn: [phanbonut.png](phanbonut.png). Ảnh mới bước 11.
- Nguồn: [thucnghiemdecisiontree/metrics/cautruccay/phanbonutladepth.csv](../../metrics/cautruccay/phanbonutladepth.csv), [thucnghiemdecisiontree/metrics/cautruccay/thongtincay.json](../../metrics/cautruccay/thongtincay.json).
- Mô hình / dữ liệu: Cây chính thức; Train.
- Ý nghĩa: Đối chiếu độ sâu, nhãn tại lá và độ thuần nhất.
- Nhận xét chính: Phần lớn lá chưa thuần nhất; không cộng các điều kiện dừng chồng lấp.
- Mức độ cần thiết: Bổ sung phục vụ bảo vệ; Word tùy dung lượng.
- Mục Notebook: **8. Trực quan hóa**.
- Kích thước: 5100 × 1650 pixel; DPI=299.999; SHA256=89831b9f1b1096c89073d58b215df21a1590b1aac192d9ff048e262eb5c38641.

**26. Đường đi dự đoán Slight — collision_id=2021010287148 | Thực tế: Slight**

- Đường dẫn: [duongdislight.png](duongdislight.png). Ảnh mới bước 11.
- Nguồn: [thucnghiemdecisiontree/metrics/cautruccay/duongdidudoan.csv](../../metrics/cautruccay/duongdidudoan.csv), [thucnghiemdecisiontree/metrics/cautruccay/thongtincay.json](../../metrics/cautruccay/thongtincay.json).
- Mô hình / dữ liệu: Cây chính thức; một mẫu Train thực tế.
- Ý nghĩa: Theo dõi từng điều kiện từ gốc tới lá và quy tắc chọn lớp.
- Nhận xét chính: Đường đi và xác suất đã được kiểm tra ở bước 10.
- Mức độ cần thiết: Bổ sung phục vụ bảo vệ; Word tùy dung lượng.
- Mục Notebook: **8. Trực quan hóa**.
- Kích thước: 2700 × 5100 pixel; DPI=299.999; SHA256=4311d07ddc1d7fb56d96d219331983cdcc3c36a7d535234c8b0800d99ebc619a.

**27. Đường đi dự đoán Serious — collision_id=2021010287155 | Thực tế: Fatal**

- Đường dẫn: [duongdiserious.png](duongdiserious.png). Ảnh mới bước 11.
- Nguồn: [thucnghiemdecisiontree/metrics/cautruccay/duongdidudoan.csv](../../metrics/cautruccay/duongdidudoan.csv), [thucnghiemdecisiontree/metrics/cautruccay/thongtincay.json](../../metrics/cautruccay/thongtincay.json).
- Mô hình / dữ liệu: Cây chính thức; một mẫu Train thực tế.
- Ý nghĩa: Theo dõi từng điều kiện từ gốc tới lá và quy tắc chọn lớp.
- Nhận xét chính: Đường đi và xác suất đã được kiểm tra ở bước 10.
- Mức độ cần thiết: Bổ sung phục vụ bảo vệ; Word tùy dung lượng.
- Mục Notebook: **8. Trực quan hóa**.
- Kích thước: 2700 × 5100 pixel; DPI=299.999; SHA256=f5541a40d110f3ec3ef425850d68b352ed3804a024fb8975241b2f63229b9973.

**28. Đường đi dự đoán Fatal — collision_id=2021010287341 | Thực tế: Fatal**

- Đường dẫn: [duongdifatal.png](duongdifatal.png). Ảnh mới bước 11.
- Nguồn: [thucnghiemdecisiontree/metrics/cautruccay/duongdidudoan.csv](../../metrics/cautruccay/duongdidudoan.csv), [thucnghiemdecisiontree/metrics/cautruccay/thongtincay.json](../../metrics/cautruccay/thongtincay.json).
- Mô hình / dữ liệu: Cây chính thức; một mẫu Train thực tế.
- Ý nghĩa: Theo dõi từng điều kiện từ gốc tới lá và quy tắc chọn lớp.
- Nhận xét chính: Lá 21 có Fatal/Serious bằng xác suất.
- Mức độ cần thiết: Bổ sung phục vụ bảo vệ; ưu tiên Word.
- Mục Notebook: **8. Trực quan hóa**.
- Kích thước: 2700 × 5100 pixel; DPI=299.999; SHA256=aebf2165766e5cd8fee011ba1aac631094c48c9d03a9acdb437bf9a18708200c.

**Phạm vi, lựa chọn và giới hạn**

- Tái sử dụng MDI thăm dò Top 13/10/5 đạt chất lượng; không sao chép ảnh vào thư mục mới.
- Xuất lại permutation từ CSV vì ảnh cũ chưa ghi rõ cây thăm dò ngay trên hình; giữ nguyên ảnh cũ.
- Ghép các nội dung EDA và các ma trận Train/Validation để tránh nhiều ảnh trùng chức năng.
- Accuracy dạng đường là ảnh bổ sung theo yêu cầu; dạng cột ghép F1 là ảnh chính.
- Không tạo heatmap importance, cây toàn bộ 1165 nút, importance của biến ngoài mô hình chính thức, hoặc biểu đồ Baseline/model cũ.
- Các hình nhiều panel (importance, class weight, Information Gain và cây mức 0–3) phù hợp trang ngang hoặc xem phóng to; ba đường đi phù hợp phụ lục.
- EDA giữ nguyên Unknown, không suy luận quan hệ nhân quả; nhóm n<30 được đánh dấu *.
- Các đường C01–C42 nối các cấu hình rời rạc; không chứng minh ảnh hưởng độc lập của tham số thay đổi đồng thời.
- 56 là số ngưỡng tái dựng tại gốc, không phải log số lần đánh giá nội bộ của Scikit-learn.
- Không sửa Notebook; vị trí đề xuất dùng đúng chín tiêu đề của random_forest.ipynb.

Model SHA256 trước/sau: `d3b8013aec458e59d76dad039bd2c0e8ea29bedb92c2af24bdf8f24eb94c8ef3`.

**Hash nguồn số liệu được kiểm tra**

- `data/processed/huanluyen.csv`: `afe45f0254816881b79f1fb0e0e5ceebd10e243407c1c405e7cdb6300a05993d`
- `notebooks/random_forest.ipynb`: `4a3a1d48fe06c541af11e5d3d4ee3b49b26d3f4929c2ab5c7b90f60e4c8a84f6`
- `thucnghiemdecisiontree/metrics/anhxaphuongan.csv`: `c2c369e4c207c6e041579c470eac6ce5da0fc07b806f23ec6d04cc9b7c2ef502`
- `thucnghiemdecisiontree/metrics/cautruccay/danhsachnut.csv`: `342514e5ea2b685bfddcc2110163019296871a047aa69ac0c2f746ea9c88da94`
- `thucnghiemdecisiontree/metrics/cautruccay/duongdidudoan.csv`: `db348d1cd8d3daf0d92ed297336850f4a89395f8e7e64b92676a559ccb2dc120`
- `thucnghiemdecisiontree/metrics/cautruccay/mdichinhthuc.csv`: `5a07be7c20fdbc6ab6aac7dca9ac4e284deb4264aacf6bd008ee55996fc55918`
- `thucnghiemdecisiontree/metrics/cautruccay/phanbonutladepth.csv`: `a4c52dff76c8f84a21a94159c8496111a5972d227de8873c12cc362579a7fc2d`
- `thucnghiemdecisiontree/metrics/cautruccay/phantichnutcon.csv`: `a9d20a0c4a2ca0055886c2fb82c3f44b071c8cc1b7edaf65b5550ca4c846c2ca`
- `thucnghiemdecisiontree/metrics/cautruccay/thongtincay.json`: `4acb3bc6b9481f8dbcc3855a3377f07a2d3692985b5e20631123e098aae49182`
- `thucnghiemdecisiontree/metrics/cautruccay/tonghopungvien.csv`: `dc97f47490956683881b0496b55e28704275c8a16d7d0fd705ec6ad3bfafd456`
- `thucnghiemdecisiontree/metrics/cautruccay/ungviennutgoc.csv`: `50ac3e95d8f1c3320cdf84869e51102a13ca00b43c8686825f3886f98b3b12d9`
- `thucnghiemdecisiontree/metrics/danhgia/chenhlechchiso.csv`: `0d8099a6ba422ec109cf0d02ee4cf279e30a2a5e8ee72abf5be447fed4009e59`
- `thucnghiemdecisiontree/metrics/danhgia/chisotheolop.csv`: `5f375bc745eed4ff0b8ac80dc935ff609ce3c20bc6532414d992ee8f724eeff5`
- `thucnghiemdecisiontree/metrics/danhgia/dudoantest.csv`: `e7d8d71bfbbf4501a648a68cf98b532e59b65d1355ca49167f2e72f4a365989f`
- `thucnghiemdecisiontree/metrics/danhgia/dudoantrain.csv`: `aaff0e0aeee14e39bf07c4afa689e43f2dc90b7bcd86f2979be085f522e53892`
- `thucnghiemdecisiontree/metrics/danhgia/dudoanvalidation.csv`: `db4e1bb6c4006f74d14e01a56e305582ddb8f1619ace4d3679eadb02851582fa`
- `thucnghiemdecisiontree/metrics/danhgia/matrannhamlan.csv`: `433191b4934e026f4167b1e28a337aa59eb7e4951f8691c30164227b2153ee5f`
- `thucnghiemdecisiontree/metrics/danhgia/matrannhamlanchuanhoa.csv`: `3ce62a0e26015a9400aca1260213e5373056c2e1cf99041bcfc4a7dc609399a9`
- `thucnghiemdecisiontree/metrics/danhgia/phantichfatal.csv`: `d5f8ab674edde5730a0992de3402de081c43864262b1d7d0c5c7eac7e850215b`
- `thucnghiemdecisiontree/metrics/danhgia/thongtindanhgia.json`: `da7688490221f091c6972599d487fdbc88ecf91b13818d202933a43b5fb3d6b0`
- `thucnghiemdecisiontree/metrics/danhgia/thuctevadudoan.csv`: `b99128f7eb7ab9cd89792613e70b0b36e9688a1b01cb3c938d387752420e47b8`
- `thucnghiemdecisiontree/metrics/danhgia/thuctevadudoantheothang.csv`: `855963294b57c049398c3e130515f4ea7e15772dac4bb75f8495356d416c77d2`
- `thucnghiemdecisiontree/metrics/danhgia/tonghopchiso.csv`: `2e87b4f4aa7a1adc06ddf2a5b00df20e1a5d5c90e93ce824d33fde1ff75930a1`
- `thucnghiemdecisiontree/metrics/hoanvitonghop.csv`: `2e14d5e48544eb75a322d9f8d3ebe6419f0ad40b78113aaa66a3ff613dc6d695`
- `thucnghiemdecisiontree/metrics/hoanvitunglan.csv`: `49bb0e337d4f0e876fb8286aeca560969da58a13acc3123561ba69b0b430e147`
- `thucnghiemdecisiontree/metrics/huanluyen/ketquathucnghiem.csv`: `3bd1d29afe24627a48b80cf4cdbc58c93c214fd8e0e9b783adbcd6c53f56c881`
- `thucnghiemdecisiontree/metrics/huanluyen/sosanhphuongan.csv`: `6aef3d7a6f1b29219db48c87fd05ca62b92b018fb31f5021374cc174aea564fd`
- `thucnghiemdecisiontree/metrics/huanluyen/thongtinthucnghiem.json`: `99d5fdb8c020028198a4c1cdf63ebe42cad2eec554a8d7696d1916077357ddbd`
- `thucnghiemdecisiontree/metrics/huanluyen/top10thuoc10.csv`: `b30f12136233014b30d548d947299df98b78f30877a63e0a2327058a9498b5c4`
- `thucnghiemdecisiontree/metrics/huanluyen/top10thuoc13.csv`: `3cd67322f25b6373724c74ce78dbbb32094b9a3c90f731de1b571917118a72a8`
- `thucnghiemdecisiontree/metrics/huanluyen/top10thuoc5.csv`: `3c26c77b75c459b865229179efdcb188c341d86ed721d9bdd1a529143507df8c`
- `thucnghiemdecisiontree/metrics/huanluyen/top10tongthe.csv`: `942639f217d02f191ea4d852e97cde46165fd81627fcf73977b377f7e6cefb07`
- `thucnghiemdecisiontree/metrics/huanluyen/xephangcauhinh.csv`: `8f10a0a32ab0cb8077872c36bb4c53e82097ff4e6b81c041806b5b254571083a`
- `thucnghiemdecisiontree/metrics/kehoachthucnghiem.json`: `90cf0eeff00ba549381ad7d216ed23c64ffaee923acbf0edfa47a5e91c32a07a`
- `thucnghiemdecisiontree/metrics/mdimahoa.csv`: `c5115fc37008f3e1fa8351d9e48cd3512a2c6124bfb5773c5277c4d024590e8e`
- `thucnghiemdecisiontree/metrics/mdithuoctinh.csv`: `335fb16f2b49605876aee9238f3e4854f6af5cdc9d18fdc0cc26b199374bb769`
- `thucnghiemdecisiontree/metrics/thongtinthamdo.json`: `cc2b00902cd592441fdfca2ec59e8f088745b24fdc9f34c1815e72194609b4c7`
- `thucnghiemdecisiontree/models/cayquyetdinh.joblib`: `d3b8013aec458e59d76dad039bd2c0e8ea29bedb92c2af24bdf8f24eb94c8ef3`
- `thucnghiemdecisiontree/models/cayquyetdinh.json`: `b08c40512edf5551c24ce99dd4ae3da6507ff11a5d7b10c815007d901911ed2d`
