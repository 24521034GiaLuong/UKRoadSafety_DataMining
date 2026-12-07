"""Tiền xử lý dùng chung, chỉ học các phép biến đổi từ Train."""

if __package__:
    from .duongdan import artifact_name
else:
    from duongdan import artifact_name

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
NUMERIC_FEATURES = ["month", "hour", "speed_limit", "number_of_vehicles"]
CATEGORICAL_FEATURES = [
    "day_of_week", "season", "urban_rural", "road_type", "weather", "surface", "light"
]
BINARY_FEATURES = [
    "is_weekend", "is_rush_hour", "is_junction", "high_risk_environment"
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES
TARGET = "severity"
LABELS = ["Slight", "Serious", "Fatal"]
SPLIT_YEARS = {"train": (2021, 2023), "validation": (2024, 2024), "test": (2025, 2025)}


def validate_datasets(datasets: tuple[pd.DataFrame, ...]) -> None:
    """Kiểm tra schema, năm và collision_id trong và giữa ba tập."""
    if len(datasets) != 3:
        raise ValueError("Cần đủ ba tập Train, Validation và Test.")
    seen_ids: set[str] = set()
    for (name, (start, end)), df in zip(SPLIT_YEARS.items(), datasets):
        missing = set(FEATURES + [TARGET, "collision_id", "year"]) - set(df.columns)
        if missing or df.empty or not df.columns.is_unique:
            raise ValueError(f"{name}: dữ liệu rỗng, cột trùng hoặc thiếu cột {sorted(missing)}.")
        ids = df["collision_id"]
        if ids.isna().any() or ids.astype(str).str.strip().eq("").any() or ids.duplicated().any():
            raise ValueError(f"{name}: collision_id thiếu hoặc trùng.")
        current_ids = set(ids.astype(str))
        if seen_ids.intersection(current_ids):
            raise ValueError(f"{name}: collision_id xuất hiện ở nhiều tập.")
        seen_ids.update(current_ids)
        years = pd.to_numeric(df["year"], errors="raise")
        if not (years.between(start, end) & years.mod(1).eq(0)).all():
            raise ValueError(f"{name}: year phải thuộc giai đoạn {start}–{end}.")


def load_datasets(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, ...]:
    datasets = []
    for name in SPLIT_YEARS:
        path = Path(data_dir) / artifact_name(f"{name}.csv")
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy dữ liệu đã trích xuất: {path}")
        datasets.append(pd.read_csv(path, dtype={"collision_id": "string"}))
    result = tuple(datasets)
    validate_datasets(result)
    return result


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột: {sorted(missing)}")
    y = df[TARGET].copy()
    if not y.isin(LABELS).all():
        invalid = y.loc[~y.isin(LABELS)].unique().tolist()
        raise ValueError(f"severity thiếu hoặc không hợp lệ: {invalid}")
    return prepare_features(df), y


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Kiểm tra và chuyển kiểu đặc trưng, dùng cả khi dự đoán dữ liệu mới."""
    missing = set(FEATURES) - set(df.columns)
    if missing:
        raise ValueError(f"Thiếu đặc trưng: {sorted(missing)}")
    X = df[FEATURES].copy()
    for col in NUMERIC_FEATURES:
        values = pd.to_numeric(X[col], errors="raise").astype(float)
        if np.isinf(values).any() or (values.dropna() % 1 != 0).any():
            raise ValueError(f"{col}: cần số nguyên hữu hạn hoặc giá trị thiếu.")
        X[col] = values
    # STATS19 dùng -1 cho speed_limit thiếu/ngoài phạm vi dữ liệu.
    X["speed_limit"] = X["speed_limit"].replace(-1, np.nan)
    for col, (lower, upper) in {"month": (1, 12), "hour": (0, 23)}.items():
        if not X[col].dropna().between(lower, upper).all():
            raise ValueError(f"{col}: giá trị ngoài khoảng {lower}–{upper}.")
    for col in ["speed_limit", "number_of_vehicles"]:
        if X[col].dropna().le(0).any():
            raise ValueError(f"{col}: giá trị phải lớn hơn 0.")
    binary_values = {"true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0,
                     "1.0": 1.0, "0.0": 0.0}
    for col in BINARY_FEATURES:
        values = X[col].astype("string").str.strip().str.lower()
        invalid = values.notna() & ~values.isin(binary_values)
        if invalid.any():
            raise ValueError(f"{col}: giá trị nhị phân không hợp lệ {X.loc[invalid, col].unique().tolist()}")
        X[col] = values.map(binary_values).astype(float)
    for col in CATEGORICAL_FEATURES:
        values = X[col].dropna()
        if not values.map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError(f"{col}: cần chuỗi phân loại không rỗng hoặc giá trị thiếu.")
        X[col] = X[col].astype(object).where(X[col].notna(), np.nan)
    return X


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    binary = Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
        ("binary", binary, BINARY_FEATURES),
    ], remainder="drop")


def preprocess_datasets(datasets: tuple[pd.DataFrame, ...]) -> tuple[
    ColumnTransformer, tuple, tuple[pd.Series, ...]
]:
    """Trả về bộ xử lý đã fit, ba ma trận X và ba nhãn y theo thứ tự Train/Val/Test."""
    validate_datasets(datasets)
    pairs = [split_features_target(df) for df in datasets]
    X_train = pairs[0][0]
    empty_columns = X_train.columns[X_train.isna().all()].tolist()
    if empty_columns:
        raise ValueError(f"Train có cột hoàn toàn thiếu, không thể học imputer: {empty_columns}")
    if set(pairs[0][1]) != set(LABELS):
        raise ValueError("Train phải có đủ ba lớp Slight, Serious, Fatal.")
    preprocessor = build_preprocessor()
    matrices = (preprocessor.fit_transform(X_train),) + tuple(
        preprocessor.transform(X) for X, _ in pairs[1:]
    )
    feature_count = len(preprocessor.get_feature_names_out())
    for df, matrix in zip(datasets, matrices):
        values = matrix.data if sparse.issparse(matrix) else matrix
        if matrix.shape != (len(df), feature_count) or not np.isfinite(values).all():
            raise ValueError("Ma trận sau tiền xử lý sai kích thước hoặc có NaN/vô cực.")
    return preprocessor, matrices, tuple(y for _, y in pairs)


def main() -> None:
    datasets = load_datasets()
    for name, df in zip(SPLIT_YEARS, datasets):
        print(f"{name.capitalize()} ban đầu: {df.shape}; giá trị thiếu: {df.isna().sum().sum()}")
        print(f"  speed_limit mã thiếu -1: {df['speed_limit'].eq(-1).sum()}")
    preprocessor, matrices, labels = preprocess_datasets(datasets)
    print(f"Số đặc trưng trước tiền xử lý: {len(FEATURES)}")
    print(f"Số đặc trưng sau One-Hot Encoding: {len(preprocessor.get_feature_names_out())}")
    print("Phân bố nhãn Train:")
    print(labels[0].value_counts().reindex(LABELS, fill_value=0).to_string())
    for name, matrix in zip(SPLIT_YEARS, matrices):
        print(f"{name.capitalize()} sau tiền xử lý: {matrix.shape}")
    print("Hoàn thành tiền xử lý. Bộ xử lý chỉ fit trên Train; nhãn gốc được giữ nguyên.")


if __name__ == "__main__":
    main()
