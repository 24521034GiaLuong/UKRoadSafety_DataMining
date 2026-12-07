# UKRoadSafety_DataMining

Dự án sử dụng Decision Tree và Random Forest để phân loại mức độ nghiêm trọng của tai nạn giao thông tại Vương quốc Anh giai đoạn 2021–2025. Nguồn dữ liệu là kho dữ liệu SQL Server `UKRoadSafety_DW_NoSK`. Biến mục tiêu `severity` gồm ba lớp `Slight`, `Serious` và `Fatal`.

## Cấu trúc thư mục

```text
UKRoadSafety_DataMining/
├── .vscode/                      # Cấu hình VS Code của dự án
├── data/
│   ├── raw/                      # Dữ liệu thô trích xuất từ SQL Server
│   └── processed/                # train.csv, validation.csv và test.csv
├── models/                       # Mô hình và kết quả trung gian lưu cục bộ
│   ├── random_forest/            # Các pipeline Random Forest đã huấn luyện
│   ├── random_forest_improved/   # Điểm dự đoán trên tập validation
│   └── toiuucayquyetdinh/        # Cấu hình Decision Tree đã tối ưu
├── notebooks/
│   ├── decision_tree.ipynb
│   └── random_forest.ipynb
├── results/
│   ├── figures/                  # Biểu đồ kết quả
│   │   ├── random_forest/
│   │   │   └── report/           # Biểu đồ Random Forest dùng trong báo cáo
│   │   ├── sosanhthuctevadudoan/
│   │   └── toiuucayquyetdinh/
│   └── metrics/                  # Chỉ số đánh giá, ma trận nhầm lẫn và dự đoán
│       ├── random_forest/
│       └── toiuucayquyetdinh/
├── sql/
│   └── extract_dataset.sql
├── src/
│   ├── __init__.py
│   ├── db_connection.py          # Kết nối SQL Server
│   ├── data_extraction.py        # Trích xuất dữ liệu
│   ├── preprocessing.py          # Tiền xử lý dùng chung
│   ├── evaluation.py             # Đánh giá mô hình
│   ├── duongdan.py               # Đường dẫn dữ liệu, mô hình và kết quả
│   ├── huanluyenmohinh.py
│   ├── dudoancayquyetdinh.py
│   ├── toiuucayquyetdinh.py
│   ├── trucquanhoacayquyetdinh.py
│   ├── sosanhthuctevadudoan.py
│   ├── fataltheothang.py
│   └── visualize_random_forest.py
├── thucnghiemdecisiontree/       # Thực nghiệm và tài liệu bàn giao Decision Tree
│   ├── src/                      # Tiền xử lý, huấn luyện, đánh giá và phân tích cây
│   ├── figures/
│   │   └── baocao/
│   ├── metrics/
│   │   ├── cautruccay/
│   │   ├── danhgia/
│   │   └── huanluyen/
│   ├── baocaobangiao.md
│   ├── danhmucbangiao.json
│   ├── danhsachcommit.txt
│   ├── kehoachgit.md
│   ├── thuvien.txt
│   └── README.md
├── .env.example                  # Mẫu cấu hình kết nối SQL Server
├── .gitignore
├── huongdanfile.md               # Hướng dẫn tra cứu tệp và bàn giao Decision Tree
├── requirements.txt
└── README.md
```

Cây trên liệt kê các thư mục chính của dự án. Git giữ cấu trúc `data/` và `models/` bằng tệp `.gitkeep`. Các tệp dữ liệu, mô hình và cấu hình kết nối `.env` được lưu riêng trên từng máy.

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
