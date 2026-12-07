"""Chốt tập thuộc tính và cấu hình; chỉ kiểm tra preprocessing, không fit cây."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import load_datasets
from .tienxuly import EXPERIMENT_FEATURES, preprocess_datasets, required_inputs

ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = ROOT / "thucnghiemdecisiontree" / "metrics"
CRITERIA = ["gini", "entropy", "log_loss"]
WEIGHTS = [None, "balanced"] + [
    dict(zip(["Slight", "Serious", "Fatal"], values))
    for values in [(1, 1, 3), (1, 2, 5), (1, 2, 10), (1, 3, 15), (1, 3, 20)]
]


def candidate_configs():
    configs = []

    def append(criterion, weight, depth, split, leaf, alpha, block):
        configs.append({
            "candidate_id": f"C{len(configs) + 1:02d}", "block": block,
            "parameters": dict(criterion=criterion, class_weight=weight,
                               max_depth=depth, min_samples_split=split,
                               min_samples_leaf=leaf, ccp_alpha=alpha,
                               random_state=42, splitter="best", max_features=None),
        })

    for criterion in CRITERIA:
        for weight in WEIGHTS:
            append(criterion, weight, 10, 50, 20, 0.0, "reference")
    structures = [
        (6, 2, 5, 0.0),
        (15, 20, 5, 0.0),
        (20, 100, 50, 0.0),
        (None, 100, 100, 0.0),
        (10, 20, 5, 0.000001),
        (15, 50, 20, 0.00001),
        (20, 100, 50, 0.0001),
    ]
    for index, structure in enumerate(structures):
        for criterion_index, criterion in enumerate(CRITERIA):
            weight = WEIGHTS[(index + 2 * criterion_index) % len(WEIGHTS)]
            append(criterion, weight, *structure, "structure")
    signatures = [json.dumps(config["parameters"], sort_keys=True) for config in configs]
    if len(configs) != 42 or len(set(signatures)) != 42:
        raise ValueError("Cần đúng 42 cấu hình không trùng tham số.")
    for config in configs:
        DecisionTreeClassifier(**config["parameters"])._validate_params()
    return configs


def feature_sets():
    path = METRICS_DIR / "mdithuoctinh.csv"
    ranking = pd.read_csv(path)
    expected = ["speed_limit", "number_of_vehicles", "hour", "road_type", "light",
                "month", "day_of_week", "weather", "season", "urban_rural",
                "surface", "is_rush_hour", "is_weekend"]
    if (ranking.original_feature.tolist() != expected
            or ranking["rank"].tolist() != list(range(1, 14))
            or not ranking.importance.is_monotonic_decreasing
            or not np.isclose(ranking.importance.sum(), 1)
            or set(expected) != set(EXPERIMENT_FEATURES)):
        raise ValueError("Thứ hạng MDI không khớp kết quả đã chốt.")
    return [dict(variant_id=f"thuoc{count}", features=ranking.original_feature.head(count).tolist())
            for count in [13, 10, 5]]


def main():
    plan_path = METRICS_DIR / "kehoachthucnghiem.json"
    mapping_path = METRICS_DIR / "anhxaphuongan.csv"
    if plan_path.exists() or mapping_path.exists():
        raise FileExistsError("Đã có thiết kế; không ghi đè hoặc thay đổi thứ tự.")
    configs = candidate_configs()
    variants = feature_sets()
    datasets = load_datasets()
    mappings = []
    expected_counts = [48, 40, 15]
    for variant, expected_count in zip(variants, expected_counts):
        result = preprocess_datasets(datasets, variant["features"])
        mapping = result["mapping"].copy()
        assert len(mapping) == expected_count
        assert set(mapping.original_feature) == set(variant["features"])
        mapping.insert(0, "encoded_index", np.arange(len(mapping)))
        mapping.insert(0, "variant_id", variant["variant_id"])
        mappings.append(mapping)
        variant.update(n_original_features=len(variant["features"]),
                       n_encoded_features=len(mapping),
                       required_raw_inputs=required_inputs(variant["features"]),
                       shapes={name: list(matrix.shape) for name, matrix in zip(
                           ["train", "validation", "test"], result["matrices"])},
                       encoded_features=mapping.encoded_feature.tolist())
        for frame, labels, identity in zip(datasets, result["labels"], result["identities"]):
            assert labels.equals(frame.severity)
            assert identity.equals(frame[["collision_id", "year"]])
        print("PREPROCESSING", json.dumps(variant, ensure_ascii=False), flush=True)
        del result
    ranking_path = METRICS_DIR / "mdithuoctinh.csv"
    plan = dict(
        status="design_only_no_classifier_fit", ranking_source=str(ranking_path.relative_to(ROOT)),
        ranking_sha256=hashlib.sha256(ranking_path.read_bytes()).hexdigest(),
        variant_order=[variant["variant_id"] for variant in variants],
        variants=variants, configurations=configs, planned_classifier_fits=126,
        iteration_order="variant_order, then configurations in stored order",
        selection_metric="validation macro_f1", tie_rule="keep first exact maximum",
        preprocessing_fit_split="train", test_used_for_selection=False,
        fit_time_scope="classifier.fit only",
        future_result_fields=[
            "trial_order", "variant_id", "candidate_id", "n_original_features",
            "n_encoded_features", "features", "criterion", "max_depth",
            "min_samples_split", "min_samples_leaf", "class_weight", "ccp_alpha",
            "random_state", "splitter", "max_features", "training_time_seconds",
            "validation_accuracy", "validation_macro_precision", "validation_macro_recall",
            "validation_macro_f1", "validation_weighted_f1",
            *[f"validation_{label}_{metric}" for label in ["slight", "serious", "fatal"]
              for metric in ["precision", "recall", "f1_score"]],
            "tree_depth", "node_count", "decision_node_count", "leaf_count",
        ],
        future_results="thucnghiemdecisiontree/metrics/huanluyen/ (new, refuse overwrite)",
        future_evaluation_function="src.evaluation.evaluate_predictions",
    )
    serialized = json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False)
    pd.concat(mappings, ignore_index=True).to_csv(mapping_path, index=False,
                                               encoding="utf-8-sig", mode="x")
    with plan_path.open("x", encoding="utf-8") as stream:
        stream.write(serialized)
    for config in configs:
        print("CONFIG", json.dumps(config, ensure_ascii=False), flush=True)
    print("PASS: 42 unique configurations; 3 preprocessing schemas; no classifier fit.")


if __name__ == "__main__":
    main()
