"""Tiền xử lý kỹ thuật linh hoạt; không xác nhận tính hợp lệ ETL của thuộc tính."""

from functools import partial

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from src.preprocessing import (
    FEATURES, LABELS, TARGET, build_preprocessor, prepare_features,
    validate_datasets,
)

EXPERIMENT_FEATURES = [column for column in FEATURES
                       if column not in {"is_junction", "high_risk_environment"}]
DERIVED_SOURCES = {"season": "month", "is_weekend": "day_of_week",
                   "is_rush_hour": "hour"}


def required_inputs(features):
    selected = validate_features(features)
    return list(dict.fromkeys(DERIVED_SOURCES.get(column, column) for column in selected))


def validate_features(features):
    selected = list(features)
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("Danh sách thuộc tính phải khác rỗng và không trùng.")
    unknown = set(selected) - set(EXPERIMENT_FEATURES)
    if unknown:
        raise ValueError(f"Thuộc tính không hợp lệ: {sorted(unknown)}")
    return selected


def prepare_selected(data, features):
    selected = validate_features(features)
    if not data.columns.is_unique:
        raise ValueError("Tên cột đầu vào bị trùng.")
    missing = set(required_inputs(selected)) - set(data.columns)
    if missing:
        raise ValueError(f"Thiếu thuộc tính đã chọn: {sorted(missing)}")
    expanded = data[required_inputs(selected)].reindex(columns=FEATURES)
    prepared = prepare_features(expanded)
    if "season" in selected:
        seasons = {1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring",
                   5: "Spring", 6: "Summer", 7: "Summer", 8: "Summer",
                   9: "Autumn", 10: "Autumn", 11: "Autumn", 12: "Winter"}
        prepared["season"] = prepared["month"].map(seasons)
    if "is_weekend" in selected:
        days = prepared["day_of_week"]
        valid_days = {"Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"}
        if not days.dropna().isin(valid_days).all():
            raise ValueError("Ngày trong tuần không hợp lệ để tái tạo is_weekend.")
        prepared["is_weekend"] = days.isin(["Saturday", "Sunday"]).astype(float).where(days.notna())
    if "is_rush_hour" in selected:
        hours = prepared["hour"]
        prepared["is_rush_hour"] = hours.isin([7, 8, 9, 16, 17, 18]).astype(float).where(hours.notna())
    return prepared[selected]


def build_pipeline(features):
    selected = validate_features(features)
    transformers = []
    for name, transformer, columns in build_preprocessor().transformers:
        columns = [column for column in columns if column in selected]
        if columns:
            transformers.append((name, clone(transformer), columns))
    return Pipeline([
        ("prepare", FunctionTransformer(
            partial(prepare_selected, features=tuple(selected)), validate=False,
        )),
        ("preprocessor", ColumnTransformer(transformers, remainder="drop")),
    ])


def feature_mapping(pipeline):
    preprocessor = pipeline.named_steps["preprocessor"]
    names = preprocessor.get_feature_names_out()
    owners = np.full(len(names), "", dtype=object)
    for name, transformer, columns in preprocessor.transformers_:
        if name == "remainder":
            continue
        encoder = transformer.steps[-1][1]
        if isinstance(encoder, OneHotEncoder):
            if encoder.drop is not None or encoder.min_frequency is not None or encoder.max_categories is not None:
                raise ValueError("Ánh xạ yêu cầu encoder không drop hoặc gộp mức.")
            sources = np.repeat(columns, [len(values) for values in encoder.categories_])
        else:
            sources = columns
        owners[preprocessor.output_indices_[name]] = sources
    if np.any(owners == "") or len(set(names)) != len(names):
        raise ValueError("Ánh xạ đặc trưng thiếu hoặc tên đầu ra bị trùng.")
    return pd.DataFrame({"encoded_feature": names, "original_feature": owners})


def preprocess_datasets(datasets, features):
    selected = validate_features(features)
    validate_datasets(datasets)
    inputs = tuple(frame[required_inputs(selected)].copy() for frame in datasets)
    labels = tuple(frame[TARGET].copy() for frame in datasets)
    for target in labels:
        if not target.isin(LABELS).all():
            raise ValueError("Nhãn thiếu hoặc không hợp lệ.")
    if set(labels[0]) != set(LABELS):
        raise ValueError("Train phải có đủ ba nhãn.")
    prepared_train = prepare_selected(inputs[0], selected)
    empty = prepared_train.columns[prepared_train.isna().all()].tolist()
    if empty:
        raise ValueError(f"Thuộc tính hoàn toàn thiếu trên Train: {empty}")
    pipeline = build_pipeline(selected)
    matrices = (pipeline.fit_transform(inputs[0]),) + tuple(
        pipeline.transform(data) for data in inputs[1:]
    )
    mapping = feature_mapping(pipeline)
    identities = tuple(frame[["collision_id", "year"]].copy() for frame in datasets)
    for data, target, identity, matrix in zip(inputs, labels, identities, matrices):
        values = matrix.data if sparse.issparse(matrix) else matrix
        if matrix.shape != (len(data), len(mapping)) or not np.isfinite(values).all():
            raise ValueError("Ma trận sai kích thước hoặc có NaN/vô cực.")
        if not data.index.equals(target.index) or not data.index.equals(identity.index):
            raise ValueError("X, y và định danh không khớp thứ tự.")
    return {
        "pipeline": pipeline, "inputs": inputs, "matrices": matrices,
        "labels": labels, "identities": identities, "mapping": mapping,
        "selected_features": selected, "scope": "approved_13_feature_experiment",
        "approved_for_training": True,
    }
