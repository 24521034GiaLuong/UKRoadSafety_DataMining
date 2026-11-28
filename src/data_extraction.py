
from pathlib import Path

import pandas as pd

from db_connection import get_connection

# Đường dẫn đến file SQL
sql_path = (
    Path(__file__).resolve().parent.parent
    / "sql"
    / "extract_dataset.sql"
)

# Đọc câu truy vấn SQL
query = sql_path.read_text(encoding="utf-8")

# Kết nối và lấy dữ liệu
with get_connection() as conn:
    cursor = conn.cursor()
    cursor.execute(query)

    columns = [column[0] for column in cursor.description]
    rows = cursor.fetchall()

    df = pd.DataFrame.from_records(
        (tuple(row) for row in rows),
        columns=columns
    )

# Hiển thị kết quả
print("Số dòng:", len(df))
print("Số cột:", len(df.columns))
print("\n5 dòng đầu tiên:")
print(df.head())

print("\nDanh sách cột:")
print(df.columns.tolist())

# 1. Kiểm tra kích thước dữ liệu
print("Kích thước:", df.shape)

# 2. Kiểm tra bản ghi trùng
print("Collision ID trùng:", df["collision_id"].duplicated().sum())

# 3. Kiểm tra giá trị NULL
print("\nGiá trị NULL:")
print(df.isnull().sum())

# 4. Kiểm tra phân bố mức độ nghiêm trọng
print("\nPhân bố Severity:")
print(df["severity"].value_counts())

# 5. Kiểm tra số lượng theo năm
print("\nSố lượng theo năm:")
print(df["year"].value_counts().sort_index())

# 6. Kiểm tra phân bố Severity theo năm
print("\nSeverity theo năm:")
print(pd.crosstab(df["year"], df["severity"]))


# ==========================================
# CHIA DATASET THEO THỜI GIAN
# ==========================================

train_df = df[df["year"].between(2021, 2023)].copy()
val_df = df[df["year"] == 2024].copy()
test_df = df[df["year"] == 2025].copy()

# Kiểm tra dữ liệu không bị thiếu khi chia
assert len(train_df) + len(val_df) + len(test_df) == len(df)

# Kiểm tra không có tai nạn xuất hiện ở nhiều tập
assert set(train_df["collision_id"]).isdisjoint(val_df["collision_id"])
assert set(train_df["collision_id"]).isdisjoint(test_df["collision_id"])
assert set(val_df["collision_id"]).isdisjoint(test_df["collision_id"])

print("\n=== DATA SPLITTING ===")
print("Train:", train_df.shape)
print("Validation:", val_df.shape)
print("Test:", test_df.shape)

# Lưu vào thư mục data/processed
from pathlib import Path

output_dir = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "processed"
)
output_dir.mkdir(parents=True, exist_ok=True)

train_df.to_csv(output_dir / "train.csv", index=False)
val_df.to_csv(output_dir / "validation.csv", index=False)
test_df.to_csv(output_dir / "test.csv", index=False)

print("\nĐã lưu 3 tập dữ liệu thành công!")
