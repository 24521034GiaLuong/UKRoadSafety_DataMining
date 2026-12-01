"""Nạp pipeline Decision Tree và dự đoán theo quy tắc trong metadata."""

import json
from pathlib import Path

import joblib
import numpy as np

from src.duongdan import artifact_name
from src.preprocessing import FEATURES, LABELS

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "toiuucayquyetdinh" / artifact_name("cay_quyet_dinh_fatal_recall.joblib")


def predict_with_fatal_threshold(model, probabilities, threshold: float) -> np.ndarray:
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Ngưỡng Fatal phải nằm trong [0, 1].")
    classes = np.asarray(model.classes_)
    if set(classes) != set(LABELS):
        raise ValueError("Mô hình phải có đủ ba lớp Slight, Serious, Fatal.")
    probabilities = np.asarray(probabilities)
    if probabilities.ndim != 2 or probabilities.shape[1] != len(classes):
        raise ValueError("Ma trận xác suất không khớp với các lớp của mô hình.")
    fatal_column = int(np.flatnonzero(classes == "Fatal")[0])
    nonfatal_classes = [label for label in LABELS if label != "Fatal"]
    nonfatal_columns = [int(np.flatnonzero(classes == label)[0]) for label in nonfatal_classes]
    best_nonfatal = probabilities[:, nonfatal_columns].argmax(axis=1)
    predictions = np.asarray(nonfatal_classes, dtype=object)[best_nonfatal]
    predictions[probabilities[:, fatal_column] >= threshold] = "Fatal"
    return predictions


def load_model(model_path=DEFAULT_MODEL):
    """Đường dẫn tương đối được tính từ thư mục gốc repository."""
    path = Path(model_path)
    if not path.is_absolute():
        path = ROOT / path
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    pipeline = joblib.load(path)
    _validate_model(pipeline, metadata)
    return pipeline, metadata


def _validate_model(pipeline, metadata):
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    if preprocessor.feature_names_in_.tolist() != FEATURES:
        raise ValueError("Đặc trưng đầu vào của pipeline không khớp với schema.")
    if preprocessor.get_feature_names_out().tolist() != metadata["feature_names"]:
        raise ValueError("Thứ tự đặc trưng đã mã hóa không khớp với metadata.")
    if metadata.get("input_features", FEATURES) != FEATURES:
        raise ValueError("Đặc trưng đầu vào trong metadata không khớp với schema.")
    if metadata["label_order"] != LABELS or set(classifier.classes_) != set(LABELS):
        raise ValueError("Nhãn của mô hình không khớp với metadata.")
    if classifier.get_params(deep=False) != metadata["parameters"]:
        raise ValueError("Tham số mô hình không khớp với metadata.")
    _decision_rule(metadata)


def _decision_rule(metadata):
    rule = metadata.get("decision_rule", "argmax")
    threshold = metadata.get("fatal_threshold")
    if rule == "argmax" and threshold is None:
        return rule, threshold
    if rule == "fatal_probability_threshold" and isinstance(threshold, (int, float)):
        if np.isfinite(threshold) and 0 <= threshold <= 1:
            return rule, threshold
    raise ValueError("Quy tắc dự đoán hoặc ngưỡng Fatal trong metadata không hợp lệ.")


def predict_severity(pipeline, metadata, data) -> np.ndarray:
    """Dự đoán dữ liệu thô với bộ xử lý đã fit và ngưỡng Fatal từ metadata."""
    rule, threshold = _decision_rule(metadata)
    if rule == "argmax":
        return pipeline.predict(data)
    return predict_with_fatal_threshold(
        pipeline, pipeline.predict_proba(data), threshold
    )
