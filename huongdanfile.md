# Hướng dẫn vị trí file và bàn giao Decision Tree

Các đường dẫn trong tài liệu tính từ thư mục gốc repository. Danh mục được đối chiếu với filesystem hiện tại, gồm cả file chưa được Git theo dõi và file bị Git bỏ qua. Không đổi tên hoặc di chuyển các file hiện có trong lần dọn dẹp này.

## 1. Tra cứu nhanh

| Nội dung | Đường dẫn | Mô tả |
| --- | --- | --- |
| Code Decision Tree | `src/` | Dự đoán, tối ưu và trực quan hóa Decision Tree; xem mục 2 |
| Notebook | `notebooks/decision_tree.ipynb` | Notebook Decision Tree, mặc định đọc artifacts đã lưu |
| Notebook thành viên khác | `notebooks/random_forest.ipynb` | Giữ nguyên; không chạy trong đợt dọn dẹp |
| Model | `models/` và `models/toiuucayquyetdinh/` | Pipeline joblib đã huấn luyện |
| Cấu hình | `models/` và `models/toiuucayquyetdinh/` | Metadata JSON cùng tên với từng joblib |
| Metrics | `results/metrics/` và `results/metrics/toiuucayquyetdinh/` | CSV kết quả và JSON quy tắc lựa chọn |
| Biểu đồ | `results/figures/` | Ảnh baseline, Random Forest và so sánh chung được giữ nguyên |
| Biểu đồ Decision Tree tối ưu | `results/figures/toiuucayquyetdinh/` | Các biểu đồ chính và nội bộ đã xác nhận |
| So sánh thực tế/dự đoán | `results/figures/sosanhthuctevadudoan/` | Ba biểu đồ số lượng trên Test 2025 |
| Dữ liệu đã chia tập | `data/processed/` | `huanluyen.csv`, `kiemdinh.csv`, `kiemtra.csv` |
| Thư mục dữ liệu thô | `data/raw/` | Hiện chỉ có `.gitkeep`, chưa có CSV raw trong repository |
| Truy vấn lấy dữ liệu | `sql/extract_dataset.sql` | Trích xuất từ `UKRoadSafety_DW_NoSK`; giữ nguyên SQL |
| Lịch sử tên đường dẫn | `danhmucdoiten.md` | Bảng đối chiếu tên cũ/mới, không phải danh mục file hiện hành |

## 2. Vai trò các module

| File | Vai trò | Lưu ý |
| --- | --- | --- |
| `src/dudoancayquyetdinh.py` | Nạp model/metadata và dự đoán theo quy tắc đã lưu | Bắt buộc dùng `predict_severity()` cho Fatal-aware |
| `src/toiuucayquyetdinh.py` | Mã nguồn thí nghiệm 25 cấu hình và chọn ngưỡng trên Validation | Giữ để tái lập; không chạy lại khi chỉ xem kết quả |
| `src/trucquanhoacayquyetdinh.py` | Biểu đồ từ CSV/model đã lưu; phân bố nhãn và sai sót Fatal | Việc gọi hàm tạo hình có thể ghi PNG; không cần chạy để đọc notebook khi ảnh đã đủ |
| `src/sosanhthuctevadudoan.py` | Tạo ba biểu đồ thực tế/dự đoán và kiểm tra với Confusion Matrix | Có inference Test khi chạy script; không cần chạy lại để bàn giao |
| `src/preprocessing.py` | Schema 15 đặc trưng, chia X/y, kiểm tra dữ liệu, imputer/encoder | Module dùng chung; giữ nguyên |
| `src/evaluation.py` | Chỉ số, classification report, confusion matrix, so sánh chung | Dùng chung với Random Forest; giữ nguyên |
| `src/huanluyenmohinh.py` | Các hàm huấn luyện/đánh giá baseline và Random Forest | Module dùng chung; không chạy huấn luyện trong dọn dẹp |
| `src/duongdan.py` | Ánh xạ tên artifacts tạo động sang tên hiện tại | Không bỏ chỉ vì chuỗi tên cũ không tồn tại trên filesystem |
| `src/__init__.py` | Bí danh tương thích module preprocessing trong joblib cũ | Cần giữ để unpickle model; không phụ thuộc cache `.pyc` cũ |
| `src/data_extraction.py` | Đọc SQL, trích xuất và lưu ba tập theo năm | Chạy trực tiếp có thể ghi lại dữ liệu; không cần cho việc đọc artifacts |
| `src/db_connection.py` | Kết nối SQL Server theo cấu hình môi trường | Giữ nguyên; kiểm tra model không cần kết nối database |

## 3. Ba model Decision Tree và cấu hình tương ứng

| Phương án | Model đã huấn luyện | Metadata cấu hình |
| --- | --- | --- |
| Baseline | `models/cayquyetdinh.joblib` | `models/cayquyetdinh.json` |
| Tối ưu Macro F1 | `models/toiuucayquyetdinh/cayquyetdinhf1trungbinh.joblib` | `models/toiuucayquyetdinh/cayquyetdinhf1trungbinh.json` |
| Fatal-aware | `models/toiuucayquyetdinh/cayquyetdinhdobaophutuvong.joblib` | `models/toiuucayquyetdinh/cayquyetdinhdobaophutuvong.json` |

Mỗi joblib chứa pipeline đã fit, gồm chuẩn hóa đầu vào, imputer/encoder và classifier; không cần tạo lại một file preprocessing riêng. JSON lưu tham số và thứ tự đặc trưng/nhãn. Baseline dùng trọng số `balanced`; hai model tối ưu dùng trọng số lớp riêng trong metadata.

Macro F1 dùng quy tắc `argmax`. Fatal-aware dùng `decision_rule="fatal_probability_threshold"` với **`fatal_threshold=0.20`**, được chọn trên Validation. Không thay ngưỡng và không dùng trực tiếp `pipeline.predict()` để thay cho quy tắc Fatal-aware.

Ví dụ nạp model, chạy từ gốc repository bằng `.venv`:

```python
from src.dudoancayquyetdinh import load_model, predict_severity

pipeline, metadata = load_model(
    "models/toiuucayquyetdinh/cayquyetdinhdobaophutuvong.joblib"
)
# predictions = predict_severity(pipeline, metadata, new_data)
```

`new_data` phải có đủ 15 cột trong `src.preprocessing.FEATURES`; không cần đưa `collision_id`, `year` hoặc `severity` vào đầu vào dự đoán.

Model/metadata Random Forest ở `models/rungngaunhien.joblib` và `models/rungngaunhien.json` thuộc thành viên khác, được giữ nguyên.

## 4. Metrics, cấu hình thử nghiệm và quy tắc lựa chọn

Các file baseline dưới đây thuộc thí nghiệm ban đầu; không nhầm với kết quả của hai model tối ưu bổ sung.

| Nội dung | File hiện có |
| --- | --- |
| Tổng hợp thí nghiệm Decision Tree ban đầu | `results/metrics/cayquyetdinh.csv` |
| Baseline và các cấu hình thử ban đầu trên Validation | `results/metrics/cayquyetdinhkiemdinh.csv` |
| Kết quả Test của phương án được chọn trong đợt ban đầu | `results/metrics/cayquyetdinhkiemtra.csv` |
| Classification report Validation | `results/metrics/baocaophanloaicayquyetdinhkiemdinh.csv` |
| Classification report Test | `results/metrics/baocaophanloaicayquyetdinhkiemtra.csv` |
| Confusion Matrix Validation | `results/metrics/matrannhamlancayquyetdinhkiemdinh.csv` |
| Confusion Matrix Test | `results/metrics/matrannhamlancayquyetdinhkiemtra.csv` |
| Các Fatal bị dự đoán sai trên Validation | `results/metrics/tuvongdudoansaicayquyetdinhkiemdinh.csv` |
| Các Fatal bị dự đoán sai trên Test | `results/metrics/tuvongdudoansaicayquyetdinhkiemtra.csv` |
| Importance của model baseline | `results/metrics/tamquantrongdactrungcayquyetdinh.csv` |
| Quy tắc cây baseline | `results/metrics/quytaccayquyetdinh.csv` |

Các file sau đều nằm trong `results/metrics/toiuucayquyetdinh/`:

| File | Mục đích |
| --- | --- |
| `cauhinhkiemdinh.csv` | Bảng 25 cấu hình bổ sung và baseline: 26 dòng, gồm cấu hình và kết quả Validation |
| `nguongtuvongkiemdinh.csv` | 156 kết quả đã lưu: 26 cấu hình × 6 ngưỡng Fatal trên Validation |
| `quytacchon.json` | Quy tắc lựa chọn, cấu hình đã chọn và ngưỡng Fatal 0.20 |
| `danhgiahuanluyen.csv` | Chỉ số Train của ba phương án |
| `danhgiakiemdinh.csv` | Chỉ số Validation của ba phương án |
| `danhgiakiemtra.csv` | Chỉ số Test của ba phương án |
| `matrannhamlankiemtracoso.csv` | Confusion Matrix Test baseline |
| `matrannhamlankiemtraf1trungbinh.csv` | Confusion Matrix Test tối ưu Macro F1 |
| `matrannhamlankiemtradobaophutuvong.csv` | Confusion Matrix Test Fatal-aware |
| `cosokiemdinhthamchieu.csv` | Kết quả Validation baseline làm tham chiếu khi tối ưu |
| `cosokiemtrathamchieu.csv` | Kết quả Test baseline làm tham chiếu; giữ phục vụ đối chiếu |

Các CSV `danhgia*.csv` đã chứa Precision, Recall, F1 theo từng lớp cho cả ba phương án. Không tạo thêm bản classification report trùng nội dung chỉ để đổi tên file. Thứ tự nhãn của Confusion Matrix là Slight, Serious, Fatal; hàng là thực tế, cột là dự đoán.

Giữ nguyên các file `rungngaunhien*.csv`, `*rungngaunhien*.csv` và `results/metrics/sosanhmohinh.csv`; chúng phục vụ Random Forest hoặc tổng hợp của nhóm.

## 5. Danh mục biểu đồ Decision Tree

### Biểu đồ chính

| File | Nội dung |
| --- | --- |
| `results/figures/toiuucayquyetdinh/phanbonhanhuanluyen.png` | Số lượng và tỷ lệ ba lớp trên Train |
| `results/figures/toiuucayquyetdinh/matrannhamlankiemtra.png` | Hai Confusion Matrix Test tối ưu Macro F1 và Fatal-aware, trình bày dạng bảng |
| `results/figures/toiuucayquyetdinh/tamquantrongdactrungtop10.png` | Top 10 importance của model tối ưu Macro F1 |
| `results/figures/toiuucayquyetdinh/saisotlopfatal.png` | Số nhận diện đúng, bỏ sót và báo nhầm Fatal trên Test |
| `results/figures/sosanhthuctevadudoan/sosanhthuctevadudoanmacro.png` | Số vụ thực tế so với dự đoán Macro F1 |
| `results/figures/sosanhthuctevadudoan/sosanhthuctevadudoanfatalaware.png` | Số vụ thực tế so với dự đoán Fatal-aware |

Các đường theo ngưỡng đã được xác nhận, hiện notebook gom vào tùy chọn `SHOW_INTERNAL_FIGURES` để phần đọc mặc định gọn hơn:

| File trong `results/figures/toiuucayquyetdinh/` | Nội dung |
| --- | --- |
| `f1trungbinhtheonguongtuvong.png` | Macro F1 theo ngưỡng Fatal trên Validation |
| `dobaophutuvongtheonguongtuvong.png` | Fatal Recall theo ngưỡng trên Validation |
| `f1tuvongtheonguongtuvong.png` | Fatal F1 theo ngưỡng trên Validation |

### Biểu đồ nội bộ và tùy chọn

| File | Vai trò |
| --- | --- |
| `results/figures/toiuucayquyetdinh/f1trungbinhkiemdinh.png` | Phân tích Macro F1 của 25 cấu hình; xem bằng `SHOW_INTERNAL_FIGURES` |
| `results/figures/toiuucayquyetdinh/dobaophutuvongkiemdinh.png` | Phân tích Fatal Recall của 25 cấu hình; xem bằng `SHOW_INTERNAL_FIGURES` |
| `results/figures/sosanhthuctevadudoan/chenhlechsoluongdudoan.png` | Chênh lệch dự đoán trừ thực tế; xem bằng `SHOW_COUNT_DIFFERENCES` |
| `results/figures/cayquyetdinhdosau3.png` | Hình cây baseline giới hạn phần hiển thị ở độ sâu 3; có tham chiếu có điều kiện trong notebook Random Forest, không xóa |

Các ảnh `matrannhamlanrungngaunhien.png`, `matrannhamlanrungngaunhienkiemdinh.png`, `tamquantrongdactrungrungngaunhien.png`, `sosanhf1trungbinh.png`, `sosanhdobaophu.png`, `sosanhf1.png` ở `results/figures/` thuộc Random Forest hoặc tổng hợp; giữ nguyên.

Số lượng dự đoán gần số thực tế không chứng minh dự đoán đúng từng vụ; khi trình bày cần đọc cùng Confusion Matrix và Precision/Recall/F1.

## 6. Dữ liệu, môi trường và trạng thái Git

| File/thư mục | Vai trò |
| --- | --- |
| `data/processed/huanluyen.csv` | Train 2021–2023; dữ liệu đầu vào chưa One-Hot Encoding |
| `data/processed/kiemdinh.csv` | Validation 2024 |
| `data/processed/kiemtra.csv` | Test 2025 |
| `data/raw/.gitkeep` | Giữ chỗ thư mục raw; không phải dữ liệu nguồn |
| `.venv/` | Môi trường Python hiện tại; không dọn cache bên trong môi trường |
| `requirements.txt` | Danh sách thư viện |
| `.env` | Cấu hình kết nối cục bộ; giữ lại, không đưa thông tin bí mật vào tài liệu hoặc Git |
| `.env.example` | Mẫu cấu hình môi trường |
| `.vscode/settings.json` | Cấu hình IDE được giữ nguyên |

`.gitignore` hiện bỏ qua `.env`, `.venv/`, cache Python và nội dung `data/`, `models/` ngoài các `.gitkeep`. Vì vậy **clone Git chưa đủ để có dữ liệu và model chạy notebook**: khi bàn giao cần chuyển kèm ba CSV processed và các cặp joblib/JSON cho người nhận theo cách phù hợp. Không sửa `.gitignore`, không thêm dữ liệu hoặc thông tin kết nối vào Git trong lần dọn dẹp này.

Nhiều module mới và kết quả CSV/PNG đang ở trạng thái untracked; một số file tracked đã có chỉnh sửa chưa commit từ trước. Những trạng thái này được giữ nguyên. Untracked không có nghĩa là file tạm và không phải tiêu chí để xóa.

## 7. Cách xem và tái sử dụng an toàn

1. Mở repository bằng môi trường `.venv`, chọn cùng Python/kernel trong IDE.
2. Mở `notebooks/decision_tree.ipynb`. Notebook mặc định đọc model/metrics/ảnh đã lưu; không chạy lại 25 cấu hình tối ưu.
3. Các phần mở rộng có cờ riêng: `SHOW_INTERNAL_FIGURES`, `SHOW_VALIDATION_CLASS_DETAILS`, `SHOW_COUNT_DIFFERENCES`, `SHOW_INFERENCE_EXAMPLE`.
4. Muốn dự đoán dữ liệu mới, dùng `load_model()` và `predict_severity()`; kiểm tra metadata Fatal-aware vẫn là 0.20.
5. Không chạy notebook Random Forest để kiểm tra dọn dẹp: notebook đó có các ô huấn luyện và ghi artifacts, thuộc phạm vi thành viên khác.

Không cần chạy lại trích xuất dữ liệu, preprocessing fit, huấn luyện, tối ưu hoặc tạo lại ảnh để đọc các kết quả đã lưu. Việc tổ chức file không giải quyết các vấn đề nguồn gốc ETL đã nêu trong phần rà soát trước.

## 8. Những gì được dọn và những gì được giữ

Chỉ dọn 10 file `.pyc` trong `src/__pycache__/`, sau khi xác nhận chúng không được Git theo dõi, đã bị ignore và không có tham chiếu trực tiếp từ code/notebook/README. Xóa thư mục cache khi đã rỗng; không đụng vào `.venv/`.

```text
src/__pycache__/__init__.cpython-313.pyc
src/__pycache__/danh_gia_mo_hinh.cpython-313.pyc
src/__pycache__/db_connection.cpython-313.pyc
src/__pycache__/du_doan_cay_quyet_dinh.cpython-313.pyc
src/__pycache__/huan_luyen_mo_hinh.cpython-313.pyc
src/__pycache__/ket_noi_csdl.cpython-313.pyc
src/__pycache__/tien_xu_ly_du_lieu.cpython-313.pyc
src/__pycache__/toi_uu_cay_quyet_dinh.cpython-313.pyc
src/__pycache__/trich_xuat_du_lieu.cpython-313.pyc
src/__pycache__/truc_quan_hoa_cay_quyet_dinh.cpython-313.pyc
```

Không tìm thấy PNG trùng byte, `.ipynb_checkpoints`, log/debug tạm hoặc CSV được xác nhận là có thể bỏ. Không xóa artifacts để giảm số lượng file. Các CSV baseline/tham chiếu và hình nội bộ được giữ để tái lập, đối chiếu hoặc phục vụ tham chiếu có điều kiện.

Không có file nào chưa xác định được mục đích buộc phải xóa hoặc chuyển chỗ. `danhmucdoiten.md` là lịch sử đổi tên, có thể nhắc đến đường dẫn không còn tồn tại; giữ nguyên tài liệu lịch sử này. Các file Random Forest và tổng hợp được giữ nhưng không rà soát nội dung để thay đổi.

## 9. Cấu trúc cuối cùng

```text
UKRoadSafety_DataMining/
├── .env, .env.example, .gitignore
├── .venv/                         Môi trường được giữ nguyên
├── .vscode/settings.json
├── README.md
├── danhmucdoiten.md
├── huongdanfile.md                Tài liệu bàn giao này
├── requirements.txt
├── data/
│   ├── raw/                       Chỉ có .gitkeep
│   └── processed/                 huanluyen.csv, kiemdinh.csv, kiemtra.csv và .gitkeep
├── models/
│   ├── cayquyetdinh.joblib, cayquyetdinh.json
│   ├── rungngaunhien.joblib, rungngaunhien.json
│   └── toiuucayquyetdinh/          Hai cặp model/metadata tối ưu
├── notebooks/
│   ├── decision_tree.ipynb
│   └── random_forest.ipynb
├── results/
│   ├── metrics/
│   │   └── toiuucayquyetdinh/      Thí nghiệm tối ưu, bên cạnh metrics baseline/RF/tổng hợp
│   └── figures/
│       ├── toiuucayquyetdinh/      Biểu đồ chính và nội bộ
│       └── sosanhthuctevadudoan/   Ba ảnh so sánh số lượng
├── sql/extract_dataset.sql
└── src/                           11 module Python; không giữ cache sinh tự động
```

Các `.gitkeep` có sẵn trong `data/`, `models/`, `results/` được giữ nguyên. Không commit hoặc push Git trong lần dọn dẹp.
