"""Đánh giá kết quả phân loại mức độ nghiêm trọng của tai nạn."""

from src.duongdan import artifact_name

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
)

from .preprocessing import LABELS

ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = ROOT / "results" / "metrics"
FIGURES_DIR = ROOT / "results" / "figures"


def evaluate_predictions(y_true, y_pred, training_time: float) -> tuple[dict, pd.DataFrame]:
    report = classification_report(
        y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0
    )
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0),
        "training_time_seconds": training_time,
    }
    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
    fatal_index = LABELS.index("Fatal")
    metrics["fatal_as_serious_count"] = int(matrix[fatal_index, LABELS.index("Serious")])
    metrics["fatal_as_slight_count"] = int(matrix[fatal_index, LABELS.index("Slight")])
    for label in LABELS:
        for key in ["precision", "recall", "f1-score", "support"]:
            metrics[f"{label.lower()}_{key.replace('-', '_')}"] = report[label][key]
    return metrics, pd.DataFrame(report).T


def save_figure(fig, filename: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(y_true, y_pred, model_name: str, split: str) -> None:
    model_label = {"cay_quyet_dinh": "Cây quyết định", "rung_ngau_nhien": "Rừng ngẫu nhiên"}[model_name]
    fig, ax = plt.subplots(figsize=(7, 6))
    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
    ConfusionMatrixDisplay(matrix, display_labels=LABELS).plot(ax=ax, colorbar=False, values_format="d")
    split_label = "Kiểm định" if split == "validation" else "Test"
    ax.set_title(f"{model_label} — {split_label} (số mẫu)")
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thực tế")
    suffix = "" if split == "test" else "_validation"
    save_figure(fig, artifact_name(f"confusion_matrix_{model_name}{suffix}.png"))
    pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_csv(
        METRICS_DIR / artifact_name(f"confusion_matrix_{model_name}_{split}.csv"), index_label="actual / predicted"
    )


def compare_models() -> pd.DataFrame:
    paths = [METRICS_DIR / artifact_name(f"{name}.csv") for name in ["cay_quyet_dinh", "rung_ngau_nhien"]]
    if not all(path.exists() for path in paths):
        return pd.DataFrame()
    comparison = pd.concat([pd.read_csv(path).query("selected == True") for path in paths], ignore_index=True)
    columns = [
        "model", "split", "config", "macro_f1", "accuracy",
        "slight_recall", "serious_recall", "fatal_recall",
        "slight_f1_score", "serious_f1_score", "fatal_f1_score",
        "fatal_as_serious_count", "fatal_as_slight_count", "training_time_seconds",
    ]
    comparison = comparison[columns]
    comparison.to_csv(METRICS_DIR / artifact_name("so_sanh_mo_hinh.csv"), index=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    model_labels = {"cay_quyet_dinh": "Cây quyết định", "rung_ngau_nhien": "Rừng ngẫu nhiên"}
    comparison.pivot(index="model", columns="split", values="macro_f1").rename(
        index=model_labels, columns={"validation": "Validation", "test": "Test"}
    ).plot.bar(ax=ax, rot=0)
    ax.set(ylabel="Macro F1", ylim=(0, 1), xlabel="Mô hình", title="So sánh Macro F1")
    ax.legend(title="Tập dữ liệu")
    save_figure(fig, artifact_name("so_sanh_macro_f1.png"))
    test_values = comparison.loc[comparison["split"].eq("test")].set_index("model")
    recall_columns = ["slight_recall", "serious_recall", "fatal_recall"]
    recall_labels = ["Slight", "Serious", "Fatal"]
    fig, ax = plt.subplots(figsize=(9, 5))
    test_values[recall_columns].set_axis(recall_labels, axis="columns").T.rename(
        columns=model_labels
    ).plot.bar(ax=ax, rot=0)
    ax.set(ylabel="Recall", ylim=(0, 1), xlabel="Lớp thực tế", title="So sánh Recall trên Test")
    ax.legend(title="Mô hình")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=2, fontsize=8)
    save_figure(fig, artifact_name("so_sanh_recall.png"))
    f1_columns = ["slight_f1_score", "serious_f1_score", "fatal_f1_score"]
    fig, ax = plt.subplots(figsize=(9, 5))
    test_values[f1_columns].set_axis(recall_labels, axis="columns").T.rename(
        columns=model_labels
    ).plot.bar(ax=ax, rot=0)
    ax.set(ylabel="F1-score", ylim=(0, 1), xlabel="Lớp thực tế", title="So sánh F1-score từng lớp trên Test")
    ax.legend(title="Mô hình")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=2, fontsize=8)
    save_figure(fig, artifact_name("so_sanh_f1.png"))
    return comparison
