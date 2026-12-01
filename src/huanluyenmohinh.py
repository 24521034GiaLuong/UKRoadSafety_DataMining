"""Thực nghiệm hai mô hình trên cùng cách chia dữ liệu và tiêu chí lựa chọn."""

from src.duongdan import artifact_name

import json
from textwrap import fill
from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier, plot_tree

from .evaluation import (
    ROOT, METRICS_DIR, compare_models, evaluate_predictions, plot_confusion, save_figure,
)
from .preprocessing import LABELS, prepare_features


def model_configs(model_name: str) -> list[dict]:
    if model_name == "cay_quyet_dinh":
        return [
            {"name": "baseline", "criterion": "gini", "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1},
            {"name": "depth5_leaf5", "criterion": "gini", "max_depth": 5, "min_samples_split": 10, "min_samples_leaf": 5},
            {"name": "depth10_leaf10", "criterion": "gini", "max_depth": 10, "min_samples_split": 20, "min_samples_leaf": 10},
            {"name": "depth20_leaf5", "criterion": "gini", "max_depth": 20, "min_samples_split": 10, "min_samples_leaf": 5},
            {"name": "entropy15_leaf10", "criterion": "entropy", "max_depth": 15, "min_samples_split": 20, "min_samples_leaf": 10},
        ]
    if model_name == "rung_ngau_nhien":
        return [
            {"name": "baseline", "n_estimators": 100, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": "sqrt"},
            {"name": "trees200_depth20_leaf5_sqrt", "n_estimators": 200, "max_depth": 20, "min_samples_split": 10, "min_samples_leaf": 5, "max_features": "sqrt"},
            {"name": "trees300_depth30_leaf5_log2", "n_estimators": 300, "max_depth": 30, "min_samples_split": 10, "min_samples_leaf": 5, "max_features": "log2"},
            {"name": "trees200_depth10_leaf10_log2", "n_estimators": 200, "max_depth": 10, "min_samples_split": 10, "min_samples_leaf": 10, "max_features": "log2"},
        ]
    raise ValueError(f"Tên mô hình không hợp lệ: {model_name}")


def train_candidate(model_name: str, config: dict, X_train, y_train, X_validation, y_validation):
    params = {key: value for key, value in config.items() if key != "name"}
    constructor = DecisionTreeClassifier if model_name == "cay_quyet_dinh" else RandomForestClassifier
    if constructor is RandomForestClassifier:
        params["n_jobs"] = -1
    model = constructor(**params, class_weight="balanced", random_state=42)
    start = perf_counter()
    model.fit(X_train, y_train)
    elapsed = perf_counter() - start
    metrics, _ = evaluate_predictions(y_validation, model.predict(X_validation), elapsed)
    row = {"model": model_name, "config": config["name"], "split": "validation",
           "parameters": json.dumps(model.get_params(), sort_keys=True), "selected": False, **metrics}
    print(f"{model_name}/{config['name']}: Macro F1={metrics['macro_f1']:.6f}; fit={elapsed:.2f}s", flush=True)
    return model, row


def tune_model(model_name: str, configs: list[dict], matrices: tuple, labels: tuple, baseline: tuple):
    """Chỉ nhận Train và Validation; giữ mô hình tốt nhất, hòa điểm giữ cấu hình trước."""
    if len(matrices) != 2 or len(labels) != 2:
        raise ValueError("Lựa chọn cấu hình chỉ được nhận Train và Validation.")
    best_model, best_row = baseline
    rows = [best_row]
    for config in configs:
        model, row = train_candidate(model_name, config, matrices[0], labels[0], matrices[1], labels[1])
        rows.append(row)
        if best_row is None or row["macro_f1"] > best_row["macro_f1"]:
            best_model, best_row = model, row
    best_row["selected"] = True
    return best_model, pd.DataFrame(rows)


def save_importance(model, feature_names, model_name: str) -> pd.DataFrame:
    importance = pd.DataFrame({"feature": feature_names, "importance": model.feature_importances_})
    importance = importance.sort_values("importance", ascending=False).reset_index(drop=True)
    importance.to_csv(METRICS_DIR / artifact_name(f"feature_importance_{model_name}.csv"), index=False)
    fig, ax = plt.subplots(figsize=(10, 7))
    top_features = importance.head(15).sort_values("importance")
    top_features.plot.barh(x="feature", y="importance", ax=ax, legend=False)
    model_label = {"cay_quyet_dinh": "Cây quyết định", "rung_ngau_nhien": "Rừng ngẫu nhiên"}[model_name]
    ax.set(title=f"{model_label}: 15 đặc trưng quan trọng nhất", xlabel="Mức giảm impurity trung bình", ylabel="Đặc trưng")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=2, fontsize=7)
    save_figure(fig, artifact_name(f"feature_importance_{model_name}.png"))
    return importance


def decision_rules(model, feature_names) -> pd.DataFrame:
    """Lấy hai lá có nhiều mẫu Train nhất cho mỗi lớp dự đoán."""
    tree = model.tree_
    rules = []

    def visit(node: int, conditions: list[str]) -> None:
        if tree.children_left[node] == tree.children_right[node]:
            label = model.classes_[np.argmax(tree.value[node][0])]
            rules.append({"predicted_class": label, "train_samples": int(tree.n_node_samples[node]),
                          "rule": " AND ".join(conditions) or "root"})
            return
        feature = feature_names[tree.feature[node]]
        threshold = tree.threshold[node]
        visit(tree.children_left[node], conditions + [f"{feature} <= {threshold:.4g}"])
        visit(tree.children_right[node], conditions + [f"{feature} > {threshold:.4g}"])

    visit(0, [])
    return pd.DataFrame(rules).sort_values("train_samples", ascending=False).groupby("predicted_class").head(2)


def finalize_model(model_name: str, model, trials: pd.DataFrame, preprocessor, matrices, labels, datasets):
    """Cấu hình đã chốt; không fit lại và không điều chỉnh theo Test."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    selected = trials.loc[trials["selected"]].iloc[0].to_dict()
    rows = trials.to_dict("records")
    for split, index in [("validation", 1), ("test", 2)]:
        predictions = model.predict(matrices[index])
        metrics, report = evaluate_predictions(labels[index], predictions, selected["training_time_seconds"])
        if split == "test":
            rows.append({**selected, **metrics, "split": "test"})
        report.to_csv(METRICS_DIR / artifact_name(f"classification_report_{model_name}_{split}.csv"))
        plot_confusion(labels[index], predictions, model_name, split)
        fatal = datasets[index].loc[labels[index].eq("Fatal"), ["collision_id", "year", "severity"]].copy()
        fatal["predicted_severity"] = predictions[labels[index].eq("Fatal").to_numpy()]
        fatal.loc[fatal["predicted_severity"].ne("Fatal")].to_csv(
            METRICS_DIR / artifact_name(f"fatal_du_doan_sai_{model_name}_{split}.csv"), index=False
        )
    results = pd.DataFrame(rows)
    results.to_csv(METRICS_DIR / artifact_name(f"{model_name}.csv"), index=False)
    results.loc[results["split"].eq("validation")].to_csv(
        METRICS_DIR / artifact_name(f"{model_name}_validation.csv"), index=False
    )
    results.loc[results["split"].eq("test")].to_csv(
        METRICS_DIR / artifact_name(f"{model_name}_test.csv"), index=False
    )
    feature_names = preprocessor.get_feature_names_out()
    importance = save_importance(model, feature_names, model_name)
    pipeline = Pipeline([
        ("prepare", FunctionTransformer(prepare_features, validate=False)),
        ("preprocessor", preprocessor), ("classifier", model),
    ])
    model_dir = ROOT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / artifact_name(f"{model_name}.joblib")
    joblib.dump(pipeline, path, compress=3)
    restored = joblib.load(path)
    sample = datasets[1].head(100)
    np.testing.assert_array_equal(restored.predict(sample), model.predict(matrices[1][:100]))
    metadata = {"sklearn_version": sklearn.__version__, "selected_config": selected["config"],
                "parameters": model.get_params(), "selection_metric": "validation macro_f1",
                "fit_years": [2021, 2022, 2023], "refit_train_validation": False,
                "feature_names": feature_names.tolist(),
                "input_features": preprocessor.feature_names_in_.tolist(),
                "label_order": LABELS}
    (model_dir / artifact_name(f"{model_name}.json")).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if model_name == "cay_quyet_dinh":
        fig, ax = plt.subplots(figsize=(30, 14))
        display_names = [fill(name, width=24) for name in feature_names]
        plot_tree(model, feature_names=display_names, class_names=model.classes_.tolist(),
                  max_depth=3, filled=True, rounded=True, proportion=True,
                  impurity=False, precision=2, fontsize=8, ax=ax)
        ax.set_title(f"Cây đã chọn (độ sâu {model.get_depth()}); hình chỉ hiển thị độ sâu 3")
        save_figure(fig, artifact_name("cay_quyet_dinh_do_sau_3.png"))
        decision_rules(model, feature_names).to_csv(METRICS_DIR / artifact_name("quy_tac_cay_quyet_dinh.csv"), index=False)
    comparison = compare_models()
    print(results.loc[results["selected"], [
        "split", "config", "macro_f1", "fatal_recall", "fatal_f1_score",
        "fatal_as_serious_count", "fatal_as_slight_count", "training_time_seconds",
    ]].to_string(index=False))
    return results, importance, comparison
