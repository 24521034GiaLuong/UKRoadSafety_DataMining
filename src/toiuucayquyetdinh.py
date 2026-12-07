"""Tìm cấu hình Decision Tree và ngưỡng Fatal bằng Validation."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier

from src.dudoancayquyetdinh import predict_with_fatal_threshold
from src.duongdan import artifact_name
from src.preprocessing import LABELS, load_datasets, prepare_features, preprocess_datasets

ROOT = Path(__file__).resolve().parent.parent
BASELINE_MODEL = ROOT / "models" / artifact_name("cay_quyet_dinh.joblib")
BASELINE_VALIDATION = ROOT / "results" / "metrics" / artifact_name("cay_quyet_dinh_validation.csv")
BASELINE_TEST = ROOT / "results" / "metrics" / artifact_name("cay_quyet_dinh_test.csv")
METRICS_DIR = ROOT / "results" / "metrics" / "toiuucayquyetdinh"
FIGURES_DIR = ROOT / "results" / "figures" / "toiuucayquyetdinh"
MODELS_DIR = ROOT / "models" / "toiuucayquyetdinh"
THRESHOLDS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
MAX_MACRO_F1_DROP = 0.02


def evaluate(y_true, y_pred) -> tuple[dict, np.ndarray]:
    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
    fatal = LABELS.index("Fatal")
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(
            y_true, y_pred, labels=LABELS, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            y_true, y_pred, labels=LABELS, average="macro", zero_division=0
        ),
        "macro_f1": f1_score(
            y_true, y_pred, labels=LABELS, average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(
            y_true, y_pred, labels=LABELS, average="weighted", zero_division=0
        ),
        "fatal_as_serious_count": int(matrix[fatal, LABELS.index("Serious")]),
        "fatal_as_slight_count": int(matrix[fatal, LABELS.index("Slight")]),
    }
    for label in LABELS:
        metrics[f"{label.lower()}_precision"] = precision_score(
            y_true, y_pred, labels=[label], average="macro", zero_division=0
        )
        metrics[f"{label.lower()}_recall"] = recall_score(
            y_true, y_pred, labels=[label], average="macro", zero_division=0
        )
        metrics[f"{label.lower()}_f1"] = f1_score(
            y_true, y_pred, labels=[label], average="macro", zero_division=0
        )
    return metrics, matrix


def class_weight_label(weight) -> str:
    if weight == "balanced":
        return "balanced"
    return "custom_" + "_".join(
        f"{label.lower()}{weight[label]}" for label in LABELS
    )


def make_config(name, criterion, max_depth, min_samples_split, min_samples_leaf,
                class_weight="balanced", ccp_alpha=0.0) -> dict:
    return {
        "candidate_id": name,
        "criterion": criterion,
        "max_depth": max_depth,
        "min_samples_split": min_samples_split,
        "min_samples_leaf": min_samples_leaf,
        "class_weight": class_weight,
        "ccp_alpha": float(ccp_alpha),
        "random_state": 42,
    }


def candidate_configs(baseline_model, X_train, y_train) -> list[dict]:
    configs = []
    structures = [
        ("gini", 5, 10, 5),
        ("gini", 8, 20, 10),
        ("gini", 10, 50, 20),
        ("gini", 15, 50, 20),
        ("gini", 20, 100, 50),
        ("gini", None, 100, 100),
        ("entropy", 10, 50, 20),
        ("entropy", 20, 100, 50),
        ("entropy", None, 100, 100),
        ("log_loss", 10, 50, 20),
        ("log_loss", 20, 100, 50),
        ("log_loss", None, 100, 100),
    ]
    for criterion, depth, split, leaf in structures:
        name = f"{criterion}_d{depth or 'none'}_s{split}_l{leaf}"
        configs.append(make_config(name, criterion, depth, split, leaf))

    pruning_path = baseline_model.cost_complexity_pruning_path(X_train, y_train)
    positive_alphas = np.unique(pruning_path.ccp_alphas[pruning_path.ccp_alphas > 0])
    if positive_alphas.size:
        for quantile in (0.25, 0.50, 0.75):
            alpha = float(np.quantile(positive_alphas, quantile))
            configs.append(make_config(
                f"gini_pruning_q{int(quantile * 100)}", "gini", None, 2, 1,
                ccp_alpha=alpha,
            ))

    custom_weights = [
        {"Slight": 1, "Serious": 1, "Fatal": 3},
        {"Slight": 1, "Serious": 2, "Fatal": 5},
        {"Slight": 1, "Serious": 2, "Fatal": 10},
        {"Slight": 1, "Serious": 3, "Fatal": 15},
        {"Slight": 1, "Serious": 3, "Fatal": 20},
    ]
    weighted_structures = [
        ("gini_full", "gini", None, 2, 1),
        ("gini_d10", "gini", 10, 50, 20),
    ]
    for prefix, criterion, depth, split, leaf in weighted_structures:
        for weight in custom_weights:
            weight_name = class_weight_label(weight)
            configs.append(make_config(
                f"{prefix}_{weight_name}", criterion, depth, split, leaf,
                class_weight=weight,
            ))
    return configs


def model_from_config(config) -> DecisionTreeClassifier:
    return DecisionTreeClassifier(
        criterion=config["criterion"],
        max_depth=config["max_depth"],
        min_samples_split=config["min_samples_split"],
        min_samples_leaf=config["min_samples_leaf"],
        class_weight=config["class_weight"],
        ccp_alpha=config["ccp_alpha"],
        random_state=42,
    )


def metric_row(config, model, fit_seconds, train_metrics, validation_metrics) -> dict:
    row = {
        **{key: value for key, value in config.items() if key != "class_weight"},
        "class_weight": json.dumps(config["class_weight"], sort_keys=True),
        "class_weight_label": class_weight_label(config["class_weight"]),
        "training_time_seconds": fit_seconds,
        "node_count": model.tree_.node_count,
        "tree_depth": model.tree_.max_depth,
        "macro_f1_gap_train_validation": np.nan,
    }
    if train_metrics is not None:
        row["macro_f1_gap_train_validation"] = (
            train_metrics["macro_f1"] - validation_metrics["macro_f1"]
        )
        row.update({f"train_{key}": value for key, value in train_metrics.items()})
    row.update({f"validation_{key}": value for key, value in validation_metrics.items()})
    return row


def _config_parameters(config):
    return {
        "criterion": config["criterion"],
        "max_depth": config["max_depth"],
        "min_samples_split": config["min_samples_split"],
        "min_samples_leaf": config["min_samples_leaf"],
        "class_weight": json.dumps(config["class_weight"], sort_keys=True),
        "class_weight_label": class_weight_label(config["class_weight"]),
        "ccp_alpha": config["ccp_alpha"],
    }


def threshold_row(config, threshold, metrics) -> dict:
    return {
        "candidate_id": config["candidate_id"],
        **_config_parameters(config),
        "fatal_threshold": threshold,
        **metrics,
    }


def decorate_evaluation(role, config, model, fit_seconds, decision_rule,
                        threshold, metrics, split) -> dict:
    return {
        "model_role": role,
        "candidate_id": config["candidate_id"],
        "split": split,
        "decision_rule": decision_rule,
        "fatal_threshold": threshold,
        **_config_parameters(config),
        "training_time_seconds": fit_seconds,
        "node_count": model.tree_.node_count,
        "tree_depth": model.tree_.max_depth,
        **metrics,
    }


def save_pipeline(model, preprocessor, role, config, threshold=None) -> None:
    pipeline = Pipeline([
        ("prepare", FunctionTransformer(prepare_features, validate=False)),
        ("preprocessor", preprocessor),
        ("classifier", model),
    ])
    path = MODELS_DIR / artifact_name(f"cay_quyet_dinh_{role}.joblib")
    joblib.dump(pipeline, path, compress=3)
    metadata = {
        "model_role": role,
        "decision_rule": "fatal_probability_threshold" if threshold is not None else "argmax",
        "fatal_threshold": threshold,
        "threshold_selected_on": "validation" if threshold is not None else None,
        "selected_config": config["candidate_id"],
        "parameters": model.get_params(deep=False),
        "node_count": model.tree_.node_count,
        "tree_depth": model.tree_.max_depth,
        "feature_names": preprocessor.get_feature_names_out().tolist(),
        "label_order": LABELS,
        "test_used_for_selection": False,
    }
    (MODELS_DIR / artifact_name(f"cay_quyet_dinh_{role}.json")).write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def save_figures() -> None:
    from src.trucquanhoacayquyetdinh import save_optimization_figures

    save_optimization_figures(METRICS_DIR, FIGURES_DIR)


def _prepare_output_directories():
    for directory in (METRICS_DIR, FIGURES_DIR, MODELS_DIR):
        if directory.exists() and any(p.name != ".gitkeep" for p in directory.iterdir()):
            raise FileExistsError(
                f"Đã có artifacts tại {directory}. Không ghi đè hoặc đánh giá Test lại. "
                "Dùng --output-name với tên thư mục mới nếu chủ động chạy thí nghiệm khác."
            )
    for directory in (METRICS_DIR, FIGURES_DIR, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def _validation_rank(metrics):
    return metrics["macro_f1"], metrics["fatal_f1"], metrics["fatal_recall"]


def _select_fatal_row(threshold_results, macro_floor):
    eligible = threshold_results.loc[threshold_results["macro_f1"].ge(macro_floor)]
    if eligible.empty:
        return None
    return eligible.sort_values(
        ["fatal_f1", "fatal_recall", "macro_f1", "fatal_precision", "fatal_threshold"],
        ascending=False,
    ).iloc[0]


def _predict_for_choice(choice, features):
    model = choice["model"]
    threshold = choice["threshold"]
    if threshold is None:
        return model.predict(features)
    return predict_with_fatal_threshold(model, model.predict_proba(features), threshold)


def _evaluate_split(selected, features, labels, split):
    rows = []
    matrices = {}
    for role, choice in selected.items():
        predictions = _predict_for_choice(choice, features)
        metrics, matrices[role] = evaluate(labels, predictions)
        rows.append(decorate_evaluation(
            role, choice["config"], choice["model"], choice["fit_seconds"],
            choice["decision_rule"], choice["threshold"], metrics, split,
        ))
    return pd.DataFrame(rows), matrices


def _print_results(frame, title):
    columns = [
        "model_role", "candidate_id", "decision_rule", "fatal_threshold",
        "macro_f1", "fatal_precision", "fatal_recall", "fatal_f1",
        "node_count", "tree_depth",
    ]
    print(f"\n{title}:")
    print(frame[columns].to_string(index=False))


def main() -> None:
    _prepare_output_directories()

    datasets = load_datasets()
    preprocessor, matrices, labels = preprocess_datasets(datasets)
    baseline_pipeline = joblib.load(BASELINE_MODEL)
    baseline_model = baseline_pipeline.named_steps["classifier"]
    baseline_config = make_config(
        "baseline", "gini", None, 2, 1, class_weight="balanced"
    )
    reference_validation = pd.read_csv(BASELINE_VALIDATION)
    baseline_reference = reference_validation.loc[
        reference_validation["selected"].astype(str).str.lower().eq("true")
    ].iloc[0]

    baseline_fit_seconds = float(baseline_reference["training_time_seconds"])
    baseline_train_metrics, _ = evaluate(labels[0], baseline_model.predict(matrices[0]))
    baseline_val_probabilities = baseline_model.predict_proba(matrices[1])
    baseline_val_predictions = baseline_model.classes_[baseline_val_probabilities.argmax(axis=1)]
    baseline_val_metrics, _ = evaluate(labels[1], baseline_val_predictions)
    if not np.isclose(baseline_val_metrics["macro_f1"], baseline_reference["macro_f1"], atol=1e-8):
        raise ValueError("Baseline đã lưu không khớp với metrics Validation hiện có.")

    baseline_record = metric_row(
        baseline_config, baseline_model, baseline_fit_seconds,
        baseline_train_metrics, baseline_val_metrics,
    )
    comparison_rows = [baseline_record]
    threshold_rows = []
    best_macro = {
        "model": baseline_model, "config": baseline_config,
        "fit_seconds": baseline_fit_seconds, "train_metrics": baseline_train_metrics,
        "validation_metrics": baseline_val_metrics,
    }
    configs = candidate_configs(baseline_model, matrices[0], labels[0])
    config_by_id = {baseline_config["candidate_id"]: baseline_config}

    def add_threshold_rows(config, model, probabilities):
        for threshold in THRESHOLDS:
            predictions = predict_with_fatal_threshold(model, probabilities, threshold)
            metrics, _ = evaluate(labels[1], predictions)
            threshold_rows.append(threshold_row(config, threshold, metrics))

    add_threshold_rows(baseline_config, baseline_model, baseline_val_probabilities)

    for index, config in enumerate(configs, start=1):
        config_by_id[config["candidate_id"]] = config
        model = model_from_config(config)
        start = perf_counter()
        model.fit(matrices[0], labels[0])
        fit_seconds = perf_counter() - start
        probabilities = model.predict_proba(matrices[1])
        validation_predictions = model.classes_[probabilities.argmax(axis=1)]
        validation_metrics, _ = evaluate(labels[1], validation_predictions)
        record = metric_row(config, model, fit_seconds, None, validation_metrics)
        comparison_rows.append(record)
        print(
            f"{index}/{len(configs)} {config['candidate_id']}: "
            f"Macro F1={validation_metrics['macro_f1']:.4f}, "
            f"Fatal Recall={validation_metrics['fatal_recall']:.4f}",
            flush=True,
        )
        if _validation_rank(validation_metrics) > _validation_rank(best_macro["validation_metrics"]):
            best_macro = {
                "model": model, "config": config, "fit_seconds": fit_seconds,
                "validation_metrics": validation_metrics,
            }
        add_threshold_rows(config, model, probabilities)

    macro_floor = best_macro["validation_metrics"]["macro_f1"] - MAX_MACRO_F1_DROP
    threshold_frame = pd.DataFrame(threshold_rows)
    fatal_row = _select_fatal_row(threshold_frame, macro_floor)
    if fatal_row is None:
        best_fatal = {
            "model": baseline_model, "config": baseline_config, "threshold": None,
            "metrics": baseline_val_metrics, "fit_seconds": baseline_fit_seconds,
        }
    else:
        fatal_config = config_by_id[fatal_row["candidate_id"]]
        if fatal_config["candidate_id"] == best_macro["config"]["candidate_id"]:
            fatal_model = best_macro["model"]
            fatal_fit_seconds = best_macro["fit_seconds"]
        elif fatal_config["candidate_id"] == baseline_config["candidate_id"]:
            fatal_model = baseline_model
            fatal_fit_seconds = baseline_fit_seconds
        else:
            fatal_model = model_from_config(fatal_config)
            start = perf_counter()
            fatal_model.fit(matrices[0], labels[0])
            fatal_fit_seconds = perf_counter() - start
        metric_names = set(threshold_frame.columns) - {
            "candidate_id", "criterion", "max_depth", "min_samples_split",
            "min_samples_leaf", "class_weight", "class_weight_label", "ccp_alpha",
            "fatal_threshold",
        }
        best_fatal = {
            "model": fatal_model,
            "config": fatal_config,
            "threshold": float(fatal_row["fatal_threshold"]),
            "metrics": {name: float(fatal_row[name]) for name in metric_names},
            "fit_seconds": fatal_fit_seconds,
        }
    threshold_frame.to_csv(METRICS_DIR / artifact_name("nguong_fatal_validation.csv"), index=False)

    selected = {
        "baseline": {
            "model": baseline_model, "config": baseline_config,
            "fit_seconds": baseline_fit_seconds, "decision_rule": "argmax", "threshold": None,
            "train_metrics": baseline_train_metrics, "validation_metrics": baseline_val_metrics,
        },
        "macro_f1": {
            **best_macro, "decision_rule": "argmax", "threshold": None,
        },
        "fatal_recall": {
            "model": best_fatal["model"], "config": best_fatal["config"],
            "fit_seconds": best_fatal["fit_seconds"],
            "decision_rule": "fatal_probability_threshold" if best_fatal["threshold"] is not None else "argmax",
            "threshold": best_fatal["threshold"], "validation_metrics": best_fatal["metrics"],
        },
    }

    selected_train_metrics = {}
    for choice in selected.values():
        candidate_id = choice["config"]["candidate_id"]
        if candidate_id not in selected_train_metrics:
            selected_train_metrics[candidate_id], _ = evaluate(
                labels[0], choice["model"].predict(matrices[0])
            )
    for row in comparison_rows:
        metrics = selected_train_metrics.get(row["candidate_id"])
        if metrics is not None:
            row["macro_f1_gap_train_validation"] = (
                metrics["macro_f1"] - row["validation_macro_f1"]
            )
            row.update({f"train_{key}": value for key, value in metrics.items()})
    pd.DataFrame(comparison_rows).sort_values(
        "validation_macro_f1", ascending=False
    ).to_csv(METRICS_DIR / artifact_name("cau_hinh_validation.csv"), index=False)
    pd.DataFrame([baseline_reference]).to_csv(
        METRICS_DIR / artifact_name("baseline_validation_reference.csv"), index=False
    )
    selection_rule = {
        "macro_f1_reference": "best validation Macro F1",
        "maximum_macro_f1_drop": MAX_MACRO_F1_DROP,
        "fatal_candidate_floor": macro_floor,
        "fatal_candidate_ranking": ["fatal_f1", "fatal_recall", "macro_f1", "fatal_precision"],
        "fatal_thresholds": list(THRESHOLDS),
        "test_used_for_selection": False,
        "best_macro_candidate": best_macro["config"]["candidate_id"],
        "fatal_candidate": best_fatal["config"]["candidate_id"],
        "fatal_threshold": best_fatal["threshold"],
    }
    (METRICS_DIR / artifact_name("quy_tac_chon.json")).write_text(
        json.dumps(selection_rule, indent=2), encoding="utf-8"
    )

    train_frame, _ = _evaluate_split(selected, matrices[0], labels[0], "train")
    validation_frame, _ = _evaluate_split(selected, matrices[1], labels[1], "validation")
    train_frame.to_csv(METRICS_DIR / artifact_name("danh_gia_train.csv"), index=False)
    validation_frame.to_csv(METRICS_DIR / artifact_name("danh_gia_validation.csv"), index=False)

    test_frame, test_matrices = _evaluate_split(selected, matrices[2], labels[2], "test")
    for role, matrix in test_matrices.items():
        pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_csv(
            METRICS_DIR / artifact_name(f"confusion_matrix_test_{role}.csv"),
            index_label="actual / predicted",
        )
    test_frame.to_csv(METRICS_DIR / artifact_name("danh_gia_test.csv"), index=False)
    baseline_test_reference = pd.read_csv(BASELINE_TEST)
    baseline_test_reference.to_csv(METRICS_DIR / artifact_name("baseline_test_reference.csv"), index=False)

    for role in ("macro_f1", "fatal_recall"):
        choice = selected[role]
        save_pipeline(
            choice["model"], preprocessor, role, choice["config"], choice["threshold"]
        )
    save_figures()

    _print_results(validation_frame, "Validation")
    _print_results(test_frame, "Test")
    print(f"\nMacro F1 floor for Fatal-aware selection: {macro_floor:.4f}")
    print(f"Candidate configurations: {len(comparison_rows)} including baseline")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-name", default="toiuucayquyetdinh",
                        help="Tên thư mục artifacts mới trong results/metrics, results/figures và models.")
    args = parser.parse_args()
    if (not args.output_name or not args.output_name.isascii()
            or not args.output_name.isalnum() or args.output_name != args.output_name.lower()):
        parser.error("Tên thư mục phải viết thường, không dấu, chỉ gồm chữ và chữ số, viết liền.")
    METRICS_DIR = ROOT / "results" / "metrics" / args.output_name
    FIGURES_DIR = ROOT / "results" / "figures" / args.output_name
    MODELS_DIR = ROOT / "models" / args.output_name
    main()
