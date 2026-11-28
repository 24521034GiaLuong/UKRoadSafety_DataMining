# UKRoadSafety_DataMining

Dự án sử dụng Decision Tree và Random Forest để phân loại mức độ nghiêm trọng của tai nạn giao thông tại Vương quốc Anh giai đoạn 2021–2025. Nguồn dữ liệu là kho dữ liệu SQL Server `UKRoadSafety_DW_NoSK`. Biến mục tiêu `severity` gồm ba lớp `Slight`, `Serious` và `Fatal`.

## Cấu trúc thư mục

```text
UKRoadSafety_DataMining/
├── data/
│   ├── raw/                  # Dữ liệu trích xuất từ kho
│   └── processed/            # Dữ liệu sau tiền xử lý
├── src/
│   ├── __init__.py
│   ├── db_connection.py      # Cấu hình kết nối SQL Server
│   ├── data_extraction.py    # Trích xuất dữ liệu
│   ├── preprocessing.py      # Tiền xử lý dùng chung
│   └── evaluation.py         # Đánh giá mô hình
├── notebooks/
│   ├── decision_tree.ipynb
│   └── random_forest.ipynb
├── models/                   # Mô hình đã huấn luyện
├── results/
│   ├── figures/              # Biểu đồ
│   └── metrics/              # Chỉ số đánh giá
├── sql/
│   └── extract_dataset.sql
├── .gitignore
├── .env.example
├── requirements.txt
└── README.md
```

Các thư mục lưu dữ liệu, mô hình và kết quả có tệp `.gitkeep` để hai thành viên dùng chung cấu trúc qua Git/GitHub. Mỗi thành viên dùng tệp `.env` riêng trên máy của mình.

## Cài đặt môi trường trên Windows

1. Cài Python và các tiện ích mở rộng Python, Jupyter cho VS Code. Mở thư mục dự án trong VS Code.
2. Từ PowerShell tại thư mục gốc, tạo môi trường ảo và cài các gói phụ thuộc.

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. Trong VS Code, dùng **Python: Select Interpreter** để chọn `.venv`. Khi mở notebook, dùng **Select Kernel** để chọn cùng môi trường.
4. Khi cần cấu hình SQL Server, sao chép mẫu nếu máy chưa có tệp `.env`.

   ```powershell
   if (-not (Test-Path .env)) { Copy-Item .env.example .env }
   ```

   Điền tên máy chủ vào `DB_SERVER` và đặt `DB_DRIVER` theo tên trình điều khiển ODBC cho SQL Server đã cài trên máy. Mẫu dùng `DB_TRUSTED_CONNECTION=yes` cho xác thực Windows.

## Quy trình thực nghiệm dự kiến

1. Trích xuất dữ liệu giai đoạn 2021–2025 bằng truy vấn trong `sql/extract_dataset.sql`. Lưu bản trích xuất vào `data/raw/`.
2. Chia dữ liệu theo năm xảy ra tai nạn.

   | Tập dữ liệu | Năm | Mục đích |
   | --- | --- | --- |
   | Train | 2021–2023 | Học các phép biến đổi và huấn luyện mô hình |
   | Validation | 2024 | So sánh mô hình và chọn siêu tham số |
   | Test | 2025 | Đánh giá cuối cùng sau khi chốt cấu hình |

3. Áp dụng cùng các phép biến đổi đã học từ tập Train cho Validation và Test. Lưu dữ liệu đã xử lý vào `data/processed/`.
4. Chạy hai notebook trên cùng cách chia dữ liệu. So sánh Decision Tree và Random Forest trên Validation trước khi đánh giá trên Test.
5. Lưu mô hình vào `models/`, chỉ số theo từng lớp vào `results/metrics/` và biểu đồ như ma trận nhầm lẫn vào `results/figures/`.

Các mô-đun, truy vấn và notebook hiện là các tệp khởi tạo cho quy trình trên.
