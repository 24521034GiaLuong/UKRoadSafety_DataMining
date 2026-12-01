"""Trích xuất và chia dữ liệu theo năm; chỉ chạy khi thực thi trực tiếp."""

if __package__:
    from .duongdan import artifact_name
else:
    from duongdan import artifact_name

from pathlib import Path

import pandas as pd

if __package__:
    from .db_connection import get_connection
    from .preprocessing import SPLIT_YEARS, validate_datasets
else:
    from db_connection import get_connection
    from preprocessing import SPLIT_YEARS, validate_datasets

PROJECT_DIR = Path(__file__).resolve().parent.parent


def extract_dataset() -> pd.DataFrame:
    query = (PROJECT_DIR / "sql" / "extract_dataset.sql").read_text(encoding="utf-8")
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(query)
        columns = [column[0] for column in cursor.description]
        return pd.DataFrame.from_records(
            (tuple(row) for row in cursor.fetchall()), columns=columns
        )


def split_by_year(df: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    datasets = tuple(
        df.loc[df["year"].between(start, end)].copy()
        for start, end in SPLIT_YEARS.values()
    )
    if sum(len(split) for split in datasets) != len(df):
        raise ValueError("Dữ liệu chứa năm thiếu hoặc ngoài giai đoạn 2021–2025.")
    validate_datasets(datasets)
    return datasets


def main() -> None:
    df = extract_dataset()
    datasets = split_by_year(df)
    output_dir = PROJECT_DIR / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, split in zip(SPLIT_YEARS, datasets):
        split.to_csv(output_dir / artifact_name(f"{name}.csv"), index=False)
        print(f"{name.capitalize()}: {split.shape}")
    print("Phân bố severity:")
    print(df["severity"].value_counts())
    print("Đã lưu ba tập dữ liệu.")


if __name__ == "__main__":
    main()
