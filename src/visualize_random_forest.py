"""Tạo năm biểu đồ báo cáo Random Forest từ các kết quả đã lưu."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


RESULTS = Path(__file__).resolve().parents[1] / "results"
METRICS = RESULTS / "metrics" / "random_forest"
REPORT = RESULTS / "figures" / "random_forest" / "report"
CLASSES = ["Slight", "Serious", "Fatal"]
VALIDATION_F1 = "Validation Macro F1"
BLUE = "#285E89"
GRAY_BLUE = "#8FA6B7"
ACCENT = "#A94714"


def percent(value, position=None):
    return f"{value:.2%}".replace(".", ",")


def save(fig, filename):
    fig.savefig(REPORT / filename, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def percent_axis(ax, axis):
    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_formatter(FuncFormatter(percent))
    ax.grid(axis=axis, color="#E3E8EC", linewidth=0.7)


def feature_selection(selected_k):
    scores = pd.read_csv(METRICS / "feature_selection_results.csv").set_index(
        "K", verify_integrity=True
    )[VALIDATION_F1].loc[list(range(1, 16))]
    fig, ax = plt.subplots(figsize=(8, 4.3), constrained_layout=True)
    ax.plot(scores.index, scores, color=BLUE, marker="o", markersize=5)
    score = scores.loc[selected_k]
    ax.scatter(selected_k, score, s=95, color=ACCENT, edgecolor="white", zorder=3)
    ax.annotate(
        f"K = {selected_k} (đã chọn) · {percent(score)}",
        (selected_k, score), xytext=(0, 13), textcoords="offset points",
        ha="right", color=ACCENT, fontweight="bold",
    )
    ax.margins(x=0.035, y=0.22)
    ax.set(title="Lựa chọn số đặc trưng", xlabel="Số đặc trưng (K)",
           ylabel="Macro F1 trên tập validation", xticks=scores.index)
    percent_axis(ax, "y")
    save(fig, "01_feature_selection.png")


def validation_scores():
    selection = pd.read_csv(METRICS / "model_selection.csv")
    selection["Model"] = selection["Model"].str.split(" (", regex=False).str[0]
    primary = selection.set_index("Model", verify_integrity=True)[VALIDATION_F1].rename(
        index={"RF-Coarse Tuning": "Coarse Tuning", "RF-Fine Tuning": "Fine Tuning"}
    )
    balanced = pd.read_csv(METRICS / "balanced_rf_results.csv", index_col="Model")
    threshold = pd.read_csv(METRICS / "threshold_tuning_results.csv")
    threshold = threshold.loc[threshold["Year"].eq(2024)].set_index("Model")
    return pd.concat([
        primary.loc[["Majority Baseline", "RF-Baseline", "RF-Balanced", "RF-Top13",
                     "Coarse Tuning", "Fine Tuning", "RF-Selected"]],
        balanced.loc[["BRF-Full", "BRF-Partial"], VALIDATION_F1],
        threshold.loc[["RF-Threshold"], "Macro F1"],
    ], verify_integrity=True)


def model_performance(final_model):
    scores = validation_scores()
    fig, ax = plt.subplots(figsize=(8.5, 5.2), constrained_layout=True)
    chosen = scores.index.get_loc(final_model)
    bars = ax.barh(scores.index, scores, color=GRAY_BLUE, height=0.65)
    bars[chosen].set_color(ACCENT)
    labels = [percent(score) for score in scores]
    labels[chosen] += " · Đã chọn"
    texts = ax.bar_label(bars, labels=labels, padding=5)
    texts[chosen].set(color=ACCENT, fontweight="bold")
    ax.invert_yaxis()
    ax.set(title="So sánh mô hình trên tập validation",
           xlabel="Macro F1 (validation 2024)", xlim=(0, scores.max() * 1.36))
    percent_axis(ax, "x")
    save(fig, "02_model_performance.png")


def confusion_matrix():
    counts = pd.read_csv(METRICS / "test_confusion_matrix.csv", index_col="Actual")
    counts = counts.loc[CLASSES, CLASSES]
    fractions = counts.div(counts.sum(axis=1), axis="index")
    fig, ax = plt.subplots(figsize=(6.4, 4.9), constrained_layout=True)
    ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
    for row, col in np.ndindex(counts.shape):
        count = f"{counts.iat[row, col]:,}".replace(",", ".")
        fraction = fractions.iat[row, col]
        ax.text(col, row, f"{count}\n({percent(fraction)})",
                ha="center", va="center", linespacing=1.5, fontsize=12,
                color="white" if fraction > 0.55 else "#172C3D")
    ax.set_xticks(range(len(CLASSES)), labels=CLASSES)
    ax.set_yticks(range(len(CLASSES)), labels=CLASSES)
    ax.set(title="Ma trận nhầm lẫn trên Test 2025", xlabel="Lớp dự đoán",
           ylabel="Lớp thực tế (% theo hàng)")
    save(fig, "03_confusion_matrix.png")


def classification_performance():
    counts = pd.read_csv(METRICS / "test_confusion_matrix.csv", index_col="Actual")
    counts = counts.loc[CLASSES, CLASSES]
    actual = counts.sum(axis=1)
    predicted = counts.sum(axis=0)
    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    positions = np.arange(len(CLASSES))
    width = 0.34
    for values, offset, label, color in [
        (actual, -width / 2, "Thực tế", BLUE),
        (predicted, width / 2, "Dự đoán", ACCENT),
    ]:
        bars = ax.bar(positions + offset, values, width=width, color=color, label=label)
        ax.bar_label(bars, labels=[f"{n:,}".replace(",", ".") for n in values], padding=4)
    ax.set_xticks(positions, labels=CLASSES)
    ax.set(title="Số vụ thực tế và dự đoán của Random Forest trên Test 2025",
           ylabel="Số vụ tai nạn", ylim=(0, max(actual.max(), predicted.max()) * 1.14))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n:,.0f}".replace(",", ".")))
    ax.grid(axis="y", color="#E3E8EC", linewidth=0.7)
    ax.legend(loc="upper right", ncol=2, frameon=False)
    save(fig, "04_classification_performance.png")


def feature_importance(features):
    table = pd.read_csv(METRICS / "feature_importance.csv")
    scores = table.set_index("Feature", verify_integrity=True).loc[features, "MDI Importance"]
    scores = scores.sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5.6), constrained_layout=True)
    bars = ax.barh(scores.index, scores, color=BLUE, height=0.65)
    ax.bar_label(bars, labels=[percent(score) for score in scores], padding=5)
    ax.invert_yaxis()
    ax.set(title="Mức độ quan trọng của đặc trưng", xlabel="Tỷ trọng MDI",
           xlim=(0, scores.max() * 1.17))
    percent_axis(ax, "x")
    save(fig, "05_feature_importance.png")


def main():
    features = json.loads((METRICS / "selected_features.json").read_text(encoding="utf-8"))
    final_model = pd.read_csv(METRICS / "final_test_results.csv")["Model"].item()
    if len(features) != 13 or len(set(features)) != 13 or final_model != "RF-Selected":
        raise ValueError("Báo cáo yêu cầu kết quả RF-Selected với 13 đặc trưng gốc.")

    REPORT.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 15, "axes.titleweight": "bold", "axes.titlepad": 14,
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#9CA7AF", "axes.facecolor": "white", "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }):
        feature_selection(len(features))
        model_performance(final_model)
        confusion_matrix()
        classification_performance()
        feature_importance(features)


if __name__ == "__main__":
    main()
