"""Tiền xử lý dữ liệu cho bài toán phân loại mức độ nghiêm trọng."""

from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ==========================================
# 1. DANH SÁCH ĐẶC TRƯNG
# ==========================================

NUMERIC_FEATURES = [
    "month",
    "hour",
    "speed_limit",
    "number_of_vehicles"
]

CATEGORICAL_FEATURES = [
    "day_of_week",
    "season",
    "urban_rural",
    "road_type",
    "weather",
    "surface",
    "light"
]

BINARY_FEATURES = [
    "is_weekend",
    "is_rush_hour",
    "is_junction",
    "high_risk_environment"
]

FEATURES = (
    NUMERIC_FEATURES
    + CATEGORICAL_FEATURES
    + BINARY_FEATURES
)

TARGET = "severity"


# ==========================================
# 2. ĐỌC 3 TẬP DỮ LIỆU
# ==========================================


def load_datasets():

    data_dir = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "processed"
    )

    train = pd.read_csv(
        data_dir / "train.csv",
        dtype={"collision_id": "string"}
    )

    val = pd.read_csv(
        data_dir / "validation.csv",
        dtype={"collision_id": "string"}
    )

    test = pd.read_csv(
        data_dir / "test.csv",
        dtype={"collision_id": "string"}
    )

    return train, val, test

# ==========================================
# 3. TÁCH X VÀ y
# ==========================================

def split_features_target(df):

    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    # Chuẩn hóa cột nhị phân thành 0/1
    for col in BINARY_FEATURES:
        X[col] = X[col].astype(int)

    return X, y


# ==========================================
# 4. TẠO PIPELINE TIỀN XỬ LÝ
# ==========================================

def build_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore"
        ))
    ])

    binary_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ("binary", binary_pipeline, BINARY_FEATURES)
    ])

    return preprocessor


# ==========================================
# 5. KIỂM TRA TIỀN XỬ LÝ
# ==========================================

if __name__ == "__main__":

    train, val, test = load_datasets()

    X_train, y_train = split_features_target(train)
    X_val, y_val = split_features_target(val)
    X_test, y_test = split_features_target(test)

    preprocessor = build_preprocessor()

    # Chỉ học cách tiền xử lý từ Train
    X_train_processed = preprocessor.fit_transform(X_train)

    # Áp dụng cho Validation và Test
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)

    print("=== DỮ LIỆU BAN ĐẦU ===")
    print("Train:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Test:", X_test.shape)

    print("\n=== SAU TIỀN XỬ LÝ ===")
    print("Train:", X_train_processed.shape)
    print("Validation:", X_val_processed.shape)
    print("Test:", X_test_processed.shape)

    print("\nSố đặc trưng ban đầu:", len(FEATURES))
    print(
        "Số đặc trưng sau mã hóa:",
        len(preprocessor.get_feature_names_out())
    )

    print("\n=== PHÂN BỐ NHÃN TRAIN ===")
    print(y_train.value_counts())

    print("\nTiền xử lý thành công!")
