# Báo cáo bước 14 — Clean Code, tích hợp và bàn giao Decision Tree

Đã hoàn thành kiểm tra và tích hợp phần Decision Tree độc lập; dừng trước bước 15. Phần tổng hợp nhóm **chưa chuyển sang Top5/C13**. Không huấn luyện, không Baseline, không đổi ngưỡng, không inference toàn Test, không commit/push.

## 1. Khôi phục trạng thái và phân biệt thay đổi

Đã đọc yêu cầu bước 14 và file thực tế, kiểm tra Git status/diff, tracked/untracked, .gitignore và đối chiếu snapshot đầu bước 14. Khi tiếp tục sau Reconnecting, cả 194 file trong snapshot còn nguyên hash: mới có audit đọc, chưa có backup, README riêng hay Notebook tích hợp. Không dùng trạng thái huấn luyện 71/126.

Notebook gốc SHA256 `367788c110958904e6772af52a0fee947427a9538b2aca844fdac2f5fc70c887` trùng snapshot bước 13. Diff với HEAD có 157 dòng thêm thuộc phiên bản cũ đã biết: hai mục Feature Importance/Permutation và cell hiển thị tương ứng. Đã so sánh source cell để tránh in base64 ảnh; không phát hiện thay đổi mới ngoài phiên bản cũ đã biết. Đây là căn cứ cho phép thay thế sau sao lưu.

Các thay đổi `.vscode/settings.json`, `README.md` chung, `notebooks/random_forest.ipynb`, `src/trucquanhoacayquyetdinh.py` và các untracked cũ đã tồn tại trước bước này; giữ nguyên. Không reset hoặc staging chúng.

## 2. File sửa, file mới và bản sao lưu

Chỉ một file đã tồn tại bị thay đổi bởi bước 14: `notebooks/decision_tree.ipynb`.

Các file mới của bước 14:

- `notebooks/.ipynb_checkpoints/decisiontreetruocbuoc14.ipynb`: sao lưu nguyên byte, 2085746 byte; được `.gitignore:5` bỏ qua; không ghi đè nếu đã tồn tại và khác nội dung.
- `thucnghiemdecisiontree/README.md`: hướng dẫn riêng, không sửa README chung.
- `thucnghiemdecisiontree/thuvien.txt`: dependency trực tiếp theo môi trường hiện tại, không sửa requirements chung.
- `thucnghiemdecisiontree/danhmucbangiao.json`: đường dẫn, phân loại, dung lượng, SHA256, tracked/ignored của từng file trong phạm vi bàn giao.
- `thucnghiemdecisiontree/baocaobangiao.md`: báo cáo này.

SHA256 backup bằng chính xác Notebook cũ: `367788c110958904e6772af52a0fee947427a9538b2aca844fdac2f5fc70c887`. Bản thực nghiệm `thucnghiemdecisiontree/notebooks/decision_tree.ipynb` vẫn nguyên hash `1ead2ec0b7258b5e5dae54f14d1d6fe4d6d2ffac5ec1ef09ecbf85ca2a56c8cc`.

Các script kiểm tra hỗ trợ và log tạm nằm ngoài repository, trong TEMP; không nằm trong danh sách file cần commit. Không xóa file cũ hoặc cache không rõ nguồn gốc.

## 3. Clean Code tám module

Đã kiểm tra AST/import, cú pháp, import thực tế, entry point, cách xử lý lỗi, đường dẫn và vai trò hàm. Tám module đều compile/import thành công, không chạy main. AST không phát hiện import không dùng; không cài ruff/pyflakes. Đây không phải chứng nhận lint toàn diện.

| Module trong `thucnghiemdecisiontree/src/` | Vai trò và kết quả |
|---|---|
| tienxuly.py | Chuẩn bị thuộc tính được chọn, pipeline và ánh xạ; giữ `prepare_selected` vì joblib tham chiếu trực tiếp. |
| phantichthuoctinh.py | Cây thăm dò, MDI, permutation; ngoại lệ ValueError tại 116 là kiểm tra âm có nhánh else báo lỗi, không âm thầm bỏ qua lỗi thực nghiệm. |
| thietkethucnghiem.py | Thiết kế cấu hình/thứ tự và tập thuộc tính; giữ hash thiết kế. |
| huanluyen.py | Train/Validation, checkpoint, kiểm tra kết quả; except tại 191 ghi lỗi rồi raise. Không chạy main. |
| danhgia.py | Đánh giá và lưu dự đoán; main có tác dụng ghi và inference, không chạy. |
| phantichcay.py | Tái dựng Entropy có trọng số, ứng viên phép chia và đường đi. |
| trucquanhoa.py | Chia chức năng EDA/importance/thực nghiệm/đánh giá/cấu trúc/catalogue; không chạy lại để tránh ghi ảnh. |
| dudoan.py | Nạp và xác thực model, đầu vào, API/CLI; ngoại lệ trả thông báo rõ, chống ghi đè CSV. |

Tên hàm/biến chính theo snake_case, đường dẫn dùng pathlib và gốc suy ra từ `__file__`, không phát hiện đường dẫn máy cá nhân hard-code trong tám source. Các số 126, 48/40/15 hoặc cấu trúc cây được dùng như invariant/hợp đồng kiểm tra; số liệu kết quả trong Notebook đọc từ artifact. Chưa có căn cứ xóa hàm public chỉ vì ít nơi gọi.

Điểm chưa sạch hoàn toàn: `phantichcay.py:52` nhận `group_sizes` từ np.unique nhưng không dùng; các hàm điều phối/phân tích dài, và hàm digest lặp giữa vài module độc lập. Giữ nguyên source trong lần bàn giao vì provenance của kết quả/checkpoint ghi hash nguồn, loader đối chiếu preprocessing. Loại biến thừa hoặc tách hàm lúc này sẽ làm hash nguồn khác với hồ sơ thực nghiệm. Không tuyên bố đã sửa điểm này; đề xuất xử lý trong một phiên bản nguồn mới, có hồ sơ chuyển tiếp và kiểm thử riêng, không sửa provenance lịch sử. Không đổi logic hoặc di chuyển callable đã pickle.

## 4. Notebook tích hợp và Run All

Notebook chính thức: `notebooks/decision_tree.ipynb`. Nội dung lấy từ bản thực nghiệm đã kiểm tra, chỉ điều chỉnh hai source cell liên quan đường dẫn danh mục hình: đường dẫn liên kết Markdown được sinh từ code và cơ sở tính relpath chuyển sang `project_dir / "notebooks"`. Sau đó lưu output từ Run All thật.

Giữ đúng tiêu đề `# Decision Tree` cùng chín mục `##` có tên/thứ tự giống Random Forest. Có 14 Markdown cell, 23 code cell, 55 bảng và 19 ảnh PNG, không lỗi output; giữ 15 biểu đồ chính. Các bảng khác nhau về split, cấp thuộc tính/mã hóa hoặc mục đích kiểm tra; không cắt bỏ nội dung khoa học chỉ để giảm dung lượng. Không thêm Baseline/mục 10, không hoàn thiện lại phần nhóm.

| Thư mục làm việc | Kết quả | Thời gian | Bảng / ảnh |
|---|---|---:|---:|
| Gốc repository | Thành công, lưu output thật | 13.767 giây | 55 / 19 |
| notebooks/ | Thành công, đối chiếu trong bộ nhớ | 11.072 giây | 55 / 19 |

Hai lần chạy có guard chặn fit/fit_transform của Pipeline, ColumnTransformer, DecisionTreeClassifier, SimpleImputer, OneHotEncoder. Mỗi lần chỉ có ba predict và ba predict_proba, mỗi lệnh một dòng Train đại diện. Guard tạm không được đưa vào Notebook bàn giao; `run_training=False` và các assertion trong Notebook được giữ. Không gọi main huấn luyện/đánh giá/ghi hình. Hash đối chiếu cuối xác minh artifact cũ không bị ghi lại.

ipykernel có cảnh báo quyền thư mục profile và transport TCP cục bộ; chúng không tạo lỗi cell. Chưa kiểm tra giao diện Notebook trên máy thành viên khác.

## 5. Model và kiểm thử dự đoán

Nạp model chính thức sau tích hợp thành công. Đã đối chiếu classifier, preprocessing, thứ tự và ánh xạ 15 đặc trưng với metadata. Top5/C13, entropy, depth10, min_samples_split50, min_samples_leaf20, class_weight Slight1/Serious3/Fatal15, ccp_alpha0, random_state42, splitter best, max_features None. Cây có 1165 nút, 582 quyết định, 583 lá; đầu vào chỉ speed_limit, number_of_vehicles, hour, road_type, light.

SHA256 giữ nguyên:

```text
d3b8013aec458e59d76dad039bd2c0e8ea29bedb92c2af24bdf8f24eb94c8ef3
```

24/24 kiểm thử dự đoán bước 12 chạy lại đạt (14.463 giây). Bao gồm 128 dòng Validation so nhãn/xác suất đã lưu, ba đường đi đại diện, tie tại lá21, kiểm tra miền/thiếu/Unknown/mức mới, CLI/API/CSV, chống ghi đè, sai hash/phiên bản, không fit. Không chạy dự đoán toàn Test.

| Mẫu đại diện | Dự đoán | Lá |
|---|---|---:|
| train_slight | Slight | 419 |
| train_serious | Serious | 16 |
| train_fatal | Fatal | 21 |

Mẫu train_serious có nhãn thật Fatal: đây là ca phân tích dự đoán Serious, không phải khẳng định dự đoán đúng. Thứ tự classes_ là Fatal/Serious/Slight; thứ tự báo cáo Slight/Serious/Fatal. Quy tắc predict mặc định, không hiệu chỉnh Fatal.

## 6. Toàn vẹn kết quả và số liệu chính thức

Đã đọc trực tiếp CSV bằng độ chính xác đầy đủ: 126 dòng, mỗi thuoc13/thuoc10/thuoc5 có 42 cấu hình, không trùng cặp variant/candidate; kiểm tra với schedule và hàm check_rows chỉ đọc. Checkpoint có 126 rows; ba pipeline tốt nhất còn đầy đủ. C13/Top5 đứng đầu theo Macro F1, tie giữ trước C20. Chỉ đọc/nạp checkpoint, không gọi huanluyen.main.

| Chỉ số | Validation | Test đã lưu |
|---|---:|---:|
| Accuracy | 0.6109960664638798 | 0.602068456045309 |
| Macro F1 | 0.3956965969637098 | 0.39232378904788123 |
| Weighted F1 | 0.636247337134595 | 0.6247393622230161 |
| Fatal Precision | 0.06568483063328424 | 0.06281935677787796 |
| Fatal Recall | 0.1484687083888149 | 0.14384033035099794 |
| Fatal F1 | 0.09107616908311211 | 0.08744769874476988 |

Test Fatal thực tế 1453, TP209, FP3118, FN1244; Fatal bị phân thành Serious842, Slight402. Nguồn `metrics/danhgia/tonghopchiso.csv`, `phantichfatal.csv`. Không thay số liệu để cải thiện báo cáo.

So snapshot đầu bước 14, chỉ Notebook chính thức thay đổi trong 194 file đã có. Toàn bộ source thực nghiệm, CSV processed, model, checkpoint, metrics, figures, bản Notebook thực nghiệm, Random Forest và module chung giữ nguyên hash.

## 7. Tương thích phần nhóm — chưa tích hợp model mới

| File và dòng | Hiện trạng | Thay đổi đề xuất cho nhóm, chưa thực hiện |
|---|---|---|
| src/data_extraction.py:28,45 | Kết nối SQL và main ghi CSV | Giữ bộ dữ liệu đã chốt; không chạy trích xuất lại để xem Notebook. |
| src/db_connection.py:16 | get_connection dùng .env và SQL Server | Không cần kết nối DB để nạp artifact; không bàn giao .env. |
| sql/extract_dataset.sql:2 | SELECT 18 trường từ Fact_Collision/Dim_Date | Đủ schema nguồn nhưng không chứng minh công thức ETL biến dẫn xuất. |
| src/preprocessing.py:19,26,76,125 | FEATURES chung 15; preprocess_datasets có fit | Dùng wrapper chọn thuộc tính của experiment; không đổi FEATURES chung hoặc gọi lại fit. |
| src/evaluation.py:19,67–79 | compare_models đọc results/metrics/cayquyetdinh.csv và RF, chọn selected, ghi sosanhmohinh.csv | Adapter đọc metrics/danhgia đã lưu; chuẩn hóa schema mà không ghi đè bảng cũ. |
| src/huanluyenmohinh.py:110,128–164 | finalize_model ghi metrics/model cũ và gọi compare_models | Không gọi finalize_model để tích hợp; tách bước tổng hợp chỉ đọc đã lưu. |
| src/dudoancayquyetdinh.py:13,48–56 | DEFAULT_MODEL cũ Fatal-aware, kiểm tra 15 FEATURES và metadata feature_names/parameters | Dùng thucnghiemdecisiontree.src.dudoan.load_model, giao diện trả predictor thay vì tuple cũ. Không chỉ đổi path. |
| src/sosanhthuctevadudoan.py:18,24–25,54,72 | Loader và model/metrics cũ, có inference Test | Đọc bảng actual/predicted và monthly mới; thay nhãn vai trò, không chạy lại Test. |
| src/taobieudobaocao.py:23,27–28,140–150 | Sử dụng model cũ, có nhiều vai trò Macro/Fatal-aware | Dùng kết quả Top5/C13 duy nhất; bỏ giả định nhiều model DT khi làm adapter mới. |
| src/fataltheothang.py:16,25,38–45 | Dùng DEFAULT_MODEL cũ và predict Test | Dùng thuctevadudoantheothang.csv đã lưu. |

Adapter đề xuất: ghép `tonghopchiso.csv` theo split với `chisotheolop.csv` theo nhãn, thêm candidate C13/thuoc5, số thuộc tính 5/số mã hóa15, trường selected và metric names theo schema nhóm. Lấy thời gian fit từ dòng C13/thuoc5 trong CSV 126 kết quả nếu cần, không đo lại. Ghi ra đích mới sau khi được đồng ý. Với dự đoán thực tế dùng loader mới; với tổng hợp dùng CSV đã lưu. So sánh RF phải ghi rõ tập thuộc tính khác, không quy mọi chênh lệch cho thuật toán.

## 8. Môi trường và khả năng tái lập

Python3.13.17; sklearn1.9.1, numpy2.5.5, pandas3.1.1, scipy1.18.1, joblib1.6.0 khớp loader/metadata. Phiên bản trực tiếp còn lại trong thuvien.txt được đọc bằng importlib.metadata. Requirements chung không pin; giữ nguyên. Không cài thêm thư viện.

Đã xác minh khả năng đọc lại kết quả, chạy Notebook và dự đoán trong môi trường hiện tại. Chưa thể coi đây là tái huấn luyện hoàn toàn tự động trên máy mới: checkpoint kiểm tra cả đường dẫn executable/nền tảng và hash nguồn (`huanluyen.py:90–105`). Cần workspace/output riêng và điều chỉnh cơ chế provenance có chủ đích trước lần thực nghiệm mới; không xóa/chỉnh metadata cũ để vượt kiểm tra. Thuvien.txt chưa là lockfile dependency gián tiếp và chưa được cài thử ở môi trường mới.

## 9. Danh mục, Git ignore và phương án bàn giao

Danh sách chi tiết từng file cùng hash/kích thước/tracked/ignore nằm trong `danhmucbangiao.json`. Danh mục không tự hash chính nó hoặc báo cáo này, không bao gồm cache. Tổng theo nhóm bên dưới được tính từ chính danh mục; dùng byte và MB thập phân.

Giữ cả hai Notebook có chủ đích: một bản tích hợp cho nhóm, một bản thực nghiệm để truy vết; backup là phiên bản cũ khác nội dung. Bộ danh mục gồm 28 hình, trong đó 27 PNG báo cáo và một MDI dùng lại; PNG permutation cũ giữ riêng làm provenance nên tổng PNG trên đĩa là 29. Không có cache/.tmp/.bak/.log trong phần thực nghiệm tại lần kiểm tra cuối; không xóa file nào.

| Nhóm đường dẫn | Trạng thái ignore hiện tại | Bàn giao |
|---|---|---|
| data/processed/*.csv | Bị ignore bởi /data/** | Gửi riêng đủ ba CSV, đối chiếu SHA256. |
| models/** ở gốc | Bị ignore bởi /models/** | Giữ model cũ, không đưa nhầm vào artifact chính thức. |
| notebooks/.ipynb_checkpoints/* | Bị ignore | Backup giữ riêng tại máy/chuyển riêng nếu cần khôi phục. |
| thucnghiemdecisiontree/models/*.joblib và models/huanluyen/* | Không bị ignore | Đề xuất gửi binary qua gói riêng; không hiểu nhầm quy tắc /models/** áp dụng ở đây. |
| metrics/huanluyen/tientrinh.joblib trong experiment | Không bị ignore | Gửi riêng và giữ để truy vết/resume có điều kiện. |
| metrics, CSV dự đoán trong experiment | Không bị ignore | Metrics nhỏ có thể review để commit; dự đoán và metadata thô ưu tiên gói riêng. |
| figures và cả hai Notebook | Không bị ignore | Notebook tích hợp và hình được chọn có thể commit sau review dung lượng. |
| .env, .venv, __pycache__ | Bị ignore | Không bàn giao secrets hoặc môi trường cục bộ. |

Hiện toàn bộ experiment còn untracked; clone repository trước commit sẽ không có các file đó. Dữ liệu/model gốc bị ignore cũng không có trong clone. Cần gói artifact giữ cấu trúc tương đối gồm models/, metrics/, figures/, dữ liệu processed và nguồn callable/shared cần thiết; nén/gửi qua nơi nhóm kiểm soát quyền truy cập và kèm danh mục hash. Provenance thô có đường dẫn executable lịch sử: gửi riêng, không đưa thông tin cá nhân không cần thiết vào Git, không sửa bản gốc.

File đề xuất commit sau review: Notebook tích hợp, tám source mới, README riêng, thuvien.txt, báo cáo này và danh mục, danh mục biểu đồ; cân nhắc metrics nhỏ/PNG theo quy định nhóm. Không commit backup, dữ liệu, .venv/.env, binary model/checkpoint hoặc CSV dự đoán lớn theo phương án đề xuất. Không stage file sửa/untracked của thành viên khác.

Các lệnh sau **chỉ là đề xuất, chưa thực hiện**; cần rà nội dung và chính sách artifact trước khi dùng:

```powershell
git diff --stat
git status --short
git add -- notebooks/decision_tree.ipynb thucnghiemdecisiontree/src/tienxuly.py thucnghiemdecisiontree/src/phantichthuoctinh.py thucnghiemdecisiontree/src/thietkethucnghiem.py thucnghiemdecisiontree/src/huanluyen.py thucnghiemdecisiontree/src/danhgia.py thucnghiemdecisiontree/src/phantichcay.py thucnghiemdecisiontree/src/trucquanhoa.py thucnghiemdecisiontree/src/dudoan.py
git add -- thucnghiemdecisiontree/README.md thucnghiemdecisiontree/thuvien.txt thucnghiemdecisiontree/baocaobangiao.md thucnghiemdecisiontree/danhmucbangiao.json thucnghiemdecisiontree/figures/baocao/danhsachbieudo.md
git diff --cached --stat
```

Không đề xuất xóa artifact quan trọng. Có thể giảm dung lượng gửi bằng cách chia gói Notebook/hình và gói raw predictions; không xóa bản truy vết. Danh sách file cần giữ để tái lập gồm tám source và shared dependency, kế hoạch 42×3, bảng MDI/mapping, CSV126, checkpoint, ba pipeline, cây thăm dò, model/metadata, dữ liệu/hash, kết quả đánh giá/cấu trúc/hình và phiên bản thư viện.

## 10. Mức sẵn sàng và điểm còn tồn tại

Sẵn sàng bàn giao **Decision Tree độc lập trong môi trường đã xác minh**. Notebook đã tích hợp và có output thật; model/dự đoán đạt kiểm thử; artifact cũ toàn vẹn. Chưa tích hợp model mới vào tổng hợp nhóm, chưa thử môi trường clone sạch, chưa có cơ chế tái huấn luyện di động đã kiểm chứng; các điểm này được báo rõ, không giải quyết bằng cách sửa module chung hoặc model hiện tại. Giữ các giới hạn khoa học trong README/Notebook. Dừng trước bước 15.

## 11. Dung lượng và kiểm tra cuối

| Nhóm | Số file | Byte | MB thập phân |
|---|---:|---:|---:|
| Du lieu processed | 3 | 70100867 | 70.101 |
| Sao luu Notebook | 1 | 2085746 | 2.086 |
| Notebook | 2 | 19150784 | 19.151 |
| Bieu do | 29 | 10410326 | 10.410 |
| Tai lieu | 3 | 46512 | 0.047 |
| Ket qua thuc nghiem | 27 | 699195 | 0.699 |
| Metadata va thiet ke | 6 | 125300 | 0.125 |
| CSV du doan | 3 | 50534158 | 50.534 |
| Checkpoint | 1 | 161651 | 0.162 |
| Model chinh thuc | 1 | 43592 | 0.044 |
| Cay tham do | 1 | 59978 | 0.060 |
| Ba pipeline tot nhat | 3 | 132728 | 0.133 |
| Ma nguon | 8 | 157486 | 0.157 |

Tổng danh mục: 88 file, 153708323 byte (153.708 MB), không tính báo cáo/danh mục tự thân và cache. Trong tổng có 3 CSV processed và backup. Hai tài liệu báo cáo/danh mục bổ sung có thể xem dung lượng trực tiếp khi đóng gói.

Đối chiếu cuối: toàn bộ hash trong danh mục khớp file trên đĩa; 194 file cũ chỉ thay đổi Notebook tích hợp. File mới đúng năm đường dẫn đã liệt kê ở mục 2. Notebook tích hợp SHA256: `88a62430e2e5d75cc5227a30c2563e18a14068b1b11a9239239f84f2ede2da9c`. Không có cell lỗi; execution_count 1–23.

## 12. Git status cuối

Git status sau bước 14 giữ danh sách đường dẫn modified/untracked trước đó; nội dung Notebook DT đã tích hợp, tài liệu mới nằm trong experiment untracked và backup bị ignore. Các dòng Random Forest/README chung xuất hiện do thay đổi trước bước 14, không phải thao tác lần này. Không staging, commit, push.

```text
 M .vscode/settings.json
 M README.md
 M notebooks/decision_tree.ipynb
 M notebooks/random_forest.ipynb
 M src/trucquanhoacayquyetdinh.py
?? danhmucdoiten.md
?? results/baocaodecisiontree/
?? results/figures/matrannhamlanrungngaunhien.png
?? results/figures/matrannhamlanrungngaunhienkiemdinh.png
?? results/figures/sosanhdobaophu.png
?? results/figures/sosanhf1.png
?? results/figures/sosanhf1trungbinh.png
?? results/figures/tamquantrongdactrungrungngaunhien.png
?? results/figures/toiuucayquyetdinh/dactrungtheotunglop.png
?? results/figures/toiuucayquyetdinh/luachondactrung.png
?? results/metrics/baocaophanloairungngaunhienkiemdinh.csv
?? results/metrics/baocaophanloairungngaunhienkiemtra.csv
?? results/metrics/matrannhamlanrungngaunhienkiemdinh.csv
?? results/metrics/matrannhamlanrungngaunhienkiemtra.csv
?? results/metrics/rungngaunhien.csv
?? results/metrics/rungngaunhienkiemdinh.csv
?? results/metrics/rungngaunhienkiemtra.csv
?? results/metrics/sosanhmohinh.csv
?? results/metrics/tamquantrongdactrungrungngaunhien.csv
?? results/metrics/toiuucayquyetdinh/dactrungtheotunglop.csv
?? results/metrics/tuvongdudoansairungngaunhienkiemdinh.csv
?? results/metrics/tuvongdudoansairungngaunhienkiemtra.csv
?? src/taobieudobaocao.py
?? thucnghiemdecisiontree/
```
