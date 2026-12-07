# Decision Tree — hướng dẫn bàn giao

Phần thực nghiệm riêng phục vụ phân loại mức độ tai nạn UK Road Safety: Slight, Serious, Fatal. Mô hình chính thức là **Top 5/C13**, chọn theo Validation Macro F1 đầy đủ, không chọn theo Test. Tài liệu này mô tả artifact đã có; không yêu cầu huấn luyện lại.

## Cấu trúc

```text
notebooks/decision_tree.ipynb           # Notebook tích hợp, tính từ gốc repository
thucnghiemdecisiontree/
  src/                                # 8 module, giữ đường dẫn để joblib nạp được
  models/cayquyetdinh.joblib            # Pipeline chính thức
  models/cayquyetdinh.json              # Metadata, ánh xạ, tham số, hash
  models/caythamdo.joblib               # Cây thăm dò phục vụ xếp hạng MDI
  models/huanluyen/                     # 3 pipeline tốt nhất theo tập thuộc tính
  metrics/                             # Feature Importance và thiết kế thực nghiệm
  metrics/huanluyen/                    # 126 kết quả, xếp hạng, checkpoint
  metrics/danhgia/                      # Chỉ số và dự đoán đã lưu của 3 tập
  metrics/cautruccay/                   # Entropy, nút, phép chia, đường đi
  figures/baocao/                       # Hình và danh mục biểu đồ
  notebooks/decision_tree.ipynb         # Bản thực nghiệm trước tích hợp, giữ đối chiếu
  thuvien.txt                          # Phiên bản trực tiếp của môi trường đã kiểm tra
  baocaobangiao.md                     # Audit bước 14 và giới hạn tích hợp nhóm
  danhmucbangiao.json                  # Danh mục file, kích thước, SHA256, Git ignore
```

## Dữ liệu và preprocessing

Ba CSV giữ nguyên ở `data/processed/`: `huanluyen.csv` (311349 dòng, 2021–2023), `kiemdinh.csv` (100927 dòng, 2024), `kiemtra.csv` (101525 dòng, 2025). Tổng 513801 vụ, mỗi tập 18 cột. `collision_id`, `year`, `severity` không đưa vào X.

Từ 15 thuộc tính ban đầu, thực nghiệm dùng 13: loại khỏi phạm vi hai biến `is_junction`, `high_risk_environment` vì chưa xác minh được nguồn gốc, **không phải đã chứng minh leakage**. Ba biến được tái tạo bằng quy tắc minh bạch đã duyệt: season từ month (12/1/2 Winter, 3–5 Spring, 6–8 Summer, 9–11 Autumn); is_weekend từ Saturday/Sunday; is_rush_hour từ hour thuộc 7/8/9/16/17/18. Đây không phải xác nhận công thức ETL gốc.

Model chính thức chỉ nhận `speed_limit`, `number_of_vehicles`, `hour`, `road_type`, `light`. Mã tốc độ -1 chuyển thành thiếu; ba biến số dùng median Train; hai biến phân loại dùng most_frequent rồi One-Hot Encoding, `handle_unknown="ignore"`, không drop mức. Các mức Unknown đã có trong Train là mức phân loại riêng. Giá trị điền chính thức: hour=15, speed_limit=30, number_of_vehicles=2; road_type=Single carriageway, light=Daylight. Pipeline đã fit chỉ transform khi dự đoán. Danh sách và ánh xạ đủ **15 đặc trưng** nằm trong JSON model; không tự tạo thứ tự cột mã hóa khác.

## Thiết kế và lựa chọn

MDI của cây thăm dò được cộng về thuộc tính gốc để cố định thứ hạng trên Train; Permutation Importance 10 lần là phân tích bổ sung trên Validation. Ba phương án 13/10/5 tương ứng 48/40/15 đặc trưng mã hóa, mỗi phương án 42 cấu hình, tổng 126. Danh sách chính xác ở `metrics/kehoachthucnghiem.json` và kết quả ở `metrics/huanluyen/ketquathucnghiem.csv`.

Chọn Validation Macro F1 cao nhất với độ chính xác đầy đủ; bằng điểm giữ cấu hình xuất hiện trước. Top5 C13 và C20 bằng điểm nên chọn C13. Không Baseline, không đổi tiêu chí theo kết quả và không tinh chỉnh ngưỡng Fatal.

```python
criterion = "entropy"
max_depth = 10
min_samples_split = 50
min_samples_leaf = 20
class_weight = {"Slight": 1, "Serious": 3, "Fatal": 15}
ccp_alpha = 0
random_state = 42
splitter = "best"
max_features = None
```

Cây sâu 10, có 1165 nút (582 nút quyết định, 583 lá). SHA256 model:

```text
d3b8013aec458e59d76dad039bd2c0e8ea29bedb92c2af24bdf8f24eb94c8ef3
```

## Kết quả đã lưu

| Chỉ số | Validation | Test |
|---|---:|---:|
| Accuracy | 0.6109960664638798 | 0.602068456045309 |
| Macro F1 | 0.3956965969637098 | 0.39232378904788123 |
| Weighted F1 | 0.636247337134595 | 0.6247393622230161 |
| Fatal Precision | 0.06568483063328424 | 0.06281935677787796 |
| Fatal Recall | 0.1484687083888149 | 0.14384033035099794 |
| Fatal F1 | 0.09107616908311211 | 0.08744769874476988 |

Test có 1453 Fatal: nhận đúng 209, bỏ sót 1244. Đây là số đọc từ `metrics/danhgia/`, không inference lại Test trong bước bàn giao.

## Môi trường và mở Notebook

Dùng Python **3.13.17** và phiên bản trong [thuvien.txt](thuvien.txt). Loader đối chiếu chính xác Python, sklearn, numpy, pandas, scipy, joblib với metadata. `requirements.txt` chung chưa pin phiên bản và chưa đủ để bảo đảm nạp đúng model. Bước 14 không cài thêm thư viện.

Trong PowerShell tại gốc repository, các lệnh kiểm tra môi trường/CLI sau đã được sử dụng:

```powershell
.\.venv\Scripts\python.exe -B --version
.\.venv\Scripts\python.exe -B -m thucnghiemdecisiontree.src.dudoan --help
```

Khi chuẩn bị máy mới, tạo môi trường Python đúng phiên bản rồi cài danh sách riêng này theo quy trình của nhóm. `thuvien.txt` pin dependency trực tiếp, không phải lockfile toàn bộ dependency gián tiếp; chưa kiểm chứng cài mới trên một máy khác.

Mở `notebooks/decision_tree.ipynb`, chọn kernel của `.venv`, rồi **Run All**. Notebook tìm gốc repository từ thư mục hiện tại, chạy được ở gốc hoặc `notebooks/`. Giữ `run_training=False`. Mặc định đọc các CSV/JSON/PNG/model đã lưu, hiển thị đánh giá Test đã có và dự đoán ba mẫu Train đại diện. Không fit preprocessing, không fit classifier, không chạy lại 126 cấu hình hay inference toàn Test. Giữ đúng chín mục đánh số như Notebook Random Forest.

Run All đã kiểm tra ở cả hai thư mục với cơ chế chặn fit/fit_transform và chặn dự đoán nhiều hơn một dòng trong Notebook. Output được lưu từ lần chạy thật ở gốc; lần chạy từ `notebooks/` đối chiếu trong bộ nhớ. Cần đủ dữ liệu và artifact để Run All, không chỉ file ipynb.

## Dự đoán

Lệnh một mẫu, chạy tại gốc repository:

```powershell
.\.venv\Scripts\python.exe -B -m thucnghiemdecisiontree.src.dudoan --tocdo 20 --sophuongtien 1 --gio 3 --loaiduong "Dual carriageway" --anhsang "Darkness - lights lit" --duongdi
```

Đọc năm dòng đầu Validation, chỉ in kết quả:

```powershell
.\.venv\Scripts\python.exe -B -m thucnghiemdecisiontree.src.dudoan --csv .\data\processed\kiemdinh.csv --dongdau 5 --duongdi
```

API Python:

```python
from thucnghiemdecisiontree.src.dudoan import load_model
model = load_model()
result = model.predict_one(speed_limit=20, number_of_vehicles=1, hour=3,
                           road_type="Dual carriageway", light="Darkness - lights lit")
```

`predict_many(df)`, `predict_csv(input_path, output_path=None, nrows=None)` và `explain_prediction(one_row_df)` cũng được hỗ trợ. Đủ năm tên cột là bắt buộc; ô thiếu dùng imputer đã lưu. CLI báo lỗi đầu vào không hợp lệ; `--xuat` chỉ tạo file mới và từ chối ghi đè. Không chạy CSV Test để kiểm tra bàn giao.

24 kiểm thử dự đoán đã đạt, gồm ba đường đi đại diện, 128 dòng Validation đối chiếu nhãn/xác suất đã lưu, CLI, thiếu/Unknown/mức mới, miền số, chống ghi đè, không fit, phát hiện sai hash/phiên bản.

## Tái lập có chủ đích

Phân biệt đọc lại kết quả với chạy lại thực nghiệm. Run All mặc định chỉ đọc lại; **không chuyển `run_training=True` trên bộ artifact bàn giao**. Các entry point `phantichthuoctinh.main`, `huanluyen.main`, `danhgia.main`, `phantichcay.main`, `trucquanhoa.main` có thể fit, inference hoặc ghi kết quả; không gọi để kiểm tra bàn giao.

Muốn tái lập từ đầu cần một workspace/output tách biệt được phê duyệt, cùng ba CSV/hash, mã nguồn, kế hoạch cấu hình, thứ tự cấu hình và phiên bản. Checkpoint ràng buộc cả hash nguồn, phiên bản, nền tảng và đường dẫn executable; chuyển máy có thể bị từ chối resume. Cần thiết kế đường dẫn output/provenance cho lần chạy mới và kiểm tra riêng trước khi huấn luyện. Bước 14 chưa thay cơ chế này và chưa kiểm chứng tái huấn luyện trên máy khác. Không xóa checkpoint hay ghi đè provenance gốc để vượt kiểm tra.

## Kết quả, biểu đồ và giới hạn

Xem [danh mục 28 biểu đồ](figures/baocao/danhsachbieudo.md): 27 PNG trong `figures/baocao/` và một PNG MDI được dùng lại từ thư mục cha; có 15 biểu đồ chính. PNG Permutation cũ ở thư mục cha còn giữ cho truy vết. Xếp hạng/top10/so sánh ở `metrics/huanluyen/`; các bảng Entropy/Information Gain ở `metrics/cautruccay/`.

Top5 thắng trong ngân sách và lần chia thời gian này; không khẳng định luôn tốt hơn hay tối ưu toàn cục. Fatal Recall còn thấp. Test đã từng xuất hiện trong thực nghiệm cũ, không gọi là holdout hoàn toàn chưa được xem. Xác suất cây có class_weight chưa hiệu chỉnh, không phải nguy cơ thực tế đã được kiểm chứng. Giải thích phép chia dùng Entropy có trọng số/Shannon Information Gain, không dùng Gini để giải thích cây chính thức. So sánh Random Forest có tập thuộc tính khác không tách riêng được tác động thuật toán.

## Bàn giao

Đọc [báo cáo audit](baocaobangiao.md) và [danh mục hash](danhmucbangiao.json) trước khi staging. Dữ liệu processed và model ở thư mục `/models/` gốc bị ignore; artifact trong `thucnghiemdecisiontree/models/` hiện **không** bị ignore. Không `git add .`, không force-add. Mã nguồn, Notebook tích hợp, README riêng và danh mục hình là nhóm ưu tiên review để commit; dữ liệu, binary, checkpoint, CSV dự đoán và provenance thô nên bàn giao qua gói riêng có kiểm soát quyền truy cập/hash.

Git clone hiện tại không mang theo những thay đổi chưa commit hoặc file bị ignore. Gói bàn giao cần giữ đường dẫn tương đối, chứa dữ liệu và artifact cần thiết; không kèm `.env`, thông tin database hay `.venv`. Metadata thô có đường dẫn môi trường lịch sử: giữ trong gói riêng, không tự chỉnh sửa provenance. Không nạp joblib không rõ nguồn gốc.

Phần tổng hợp nhóm vẫn trỏ đến Decision Tree cũ. Không chạy các script tổng hợp/huấn luyện chung để cập nhật tự động; đề xuất adapter đọc metrics đã lưu và loader mới nằm trong báo cáo. Bước 14 chưa sửa phần đó và dừng trước bước 15.
