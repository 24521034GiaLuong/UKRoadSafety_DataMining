"""Bộ biểu đồ Decision Tree tinh gọn từ CSV và model đã lưu; không fit hoặc dự đoán."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MaxNLocator

from src.duongdan import artifact_name

ROOT = Path(__file__).resolve().parent.parent
ROLES = ("baseline", "macro_f1", "fatal_recall")
ROLE_LABELS = ("Cơ sở", "Tối ưu Macro F1", "Ưu tiên lớp tử vong")
COLORS = ("#64748b", "#2563eb", "#c2410c")
CLASSES = ("Slight", "Serious", "Fatal")
METRIC_LABELS = {
    "macro_f1": "F1 trung bình các lớp (Macro F1)",
    "fatal_recall": "Độ bao phủ lớp tử vong (Recall Fatal)",
    "fatal_f1": "Điểm F1 lớp tử vong (F1 Fatal)",
}


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _style(ax, title, xlabel, ylabel):
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel, ylim=(0, 1))
    ax.set_axisbelow(True)
    ax.grid(True, color="#cbd5e1", alpha=0.5, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)


def plot_confusion_tables(matrices, titles, path, heading):
    fig, axes = plt.subplots(1, len(matrices), figsize=(5 * len(matrices), 3.7), squeeze=False)
    for ax, matrix, title in zip(axes[0], matrices, titles):
        if list(matrix.index) != list(CLASSES) or list(matrix.columns) != list(CLASSES):
            raise ValueError("Thứ tự nhãn Confusion Matrix không hợp lệ.")
        ax.axis("off")
        ax.set_title(title, pad=12, fontsize=11)
        names = ["Nhẹ", "Nặng", "Tử vong"]
        table = ax.table(
            cellText=[[f"{int(value):,}".replace(",", ".") for value in row]
                      for row in matrix.to_numpy()],
            rowLabels=names, colLabels=names, cellLoc="center", rowLoc="center",
            bbox=[0.20, 0.15, 0.78, 0.68],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        for (row, column), cell in table.get_celld().items():
            cell.set_edgecolor("#cbd5e1")
            cell.set_linewidth(0.7)
            if row == 0 or column == -1:
                cell.set_facecolor("#f1f5f9")
                cell.set_text_props(weight="bold")
        ax.text(0.60, 0.91, "Nhãn dự đoán", ha="center", transform=ax.transAxes)
        ax.text(-0.02, 0.48, "Nhãn thực tế", rotation=90, va="center", transform=ax.transAxes)
    fig.suptitle(heading, fontsize=13)
    fig.text(0.5, 0.02, "Nhẹ = Slight  |  Nặng = Serious  |  Tử vong = Fatal · Đơn vị: số vụ tai nạn", ha="center", fontsize=9)
    fig.tight_layout(rect=(0.01, 0.06, 1, 0.95))
    return _save(fig, path)


def save_selected_confusion(metrics_dir, figures_dir):
    metrics_dir, figures_dir = Path(metrics_dir), Path(figures_dir)
    matrices = [
        pd.read_csv(metrics_dir / artifact_name(f"confusion_matrix_test_{role}.csv"), index_col=0)
        for role in ("macro_f1", "fatal_recall")
    ]
    return plot_confusion_tables(
        matrices, ("Decision Tree tối ưu Macro F1", "Decision Tree Fatal-aware"),
        figures_dir / "matrannhamlankiemtra.png",
        "Ma trận nhầm lẫn trên Test — hai phương án đã chọn bằng Validation",
    )


def plot_main_feature_importance(model_path, expected_config, path):
    from src.dudoancayquyetdinh import load_model

    pipeline, metadata = load_model(model_path)
    if metadata["selected_config"] != expected_config or metadata["model_role"] != "macro_f1":
        raise ValueError("Feature Importance phải lấy từ mô hình chính tối ưu Macro F1.")
    model = pipeline.named_steps["classifier"]
    importance = pd.Series(model.feature_importances_, index=metadata["feature_names"])
    top = importance.nlargest(10).sort_values()
    feature_labels = {
        "numeric__speed_limit": "Giới hạn tốc độ",
        "numeric__number_of_vehicles": "Số phương tiện",
        "numeric__hour": "Giờ xảy ra tai nạn",
        "numeric__month": "Tháng",
        "binary__is_junction": "Tại nút giao",
        "categorical__road_type_Single carriageway": "Loại đường: Single carriageway",
        "categorical__road_type_Dual carriageway": "Loại đường: Dual carriageway",
        "categorical__road_type_Unknown": "Loại đường: không xác định",
        "categorical__light_Darkness - no lighting": "Ánh sáng: tối, không có đèn",
        "categorical__light_Daylight": "Ánh sáng: ban ngày",
    }
    fig, ax = plt.subplots(figsize=(10.5, 6.3))
    bars = ax.barh([feature_labels.get(name, name) for name in top.index], top.to_numpy(), color=COLORS[1])
    ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
    ax.set(title="Top 10 đặc trưng quan trọng — Decision Tree tối ưu Macro F1",
           xlabel="Mức giảm độ hỗn tạp (MDI)", ylabel="Đặc trưng sau mã hóa",
           xlim=(0, max(float(top.max()) * 1.18, 0.01)))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#cbd5e1", alpha=0.5, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.5, 0.02, "Trích từ mô hình đã lưu; không huấn luyện lại và không gộp các cột mã hóa.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return _save(fig, Path(path))


def plot_train_distribution(train, path):
    """Phân bố nhãn từ Train thật; không biến đổi hoặc lấy mẫu lại dữ liệu."""
    if train.empty or not set(train["year"]) == {2021, 2022, 2023}:
        raise ValueError("Cần đủ dữ liệu Train 2021–2023.")
    if not train["severity"].isin(CLASSES).all():
        raise ValueError("Nhãn Train thiếu hoặc không hợp lệ.")
    counts = train["severity"].value_counts().reindex(CLASSES, fill_value=0)
    percentages = counts / len(train) * 100
    fig, ax = plt.subplots(figsize=(10.5, 6.3))
    bars = ax.bar(CLASSES, counts, color=("#2563eb", "#d97706", "#b91c1c"), width=0.55)
    labels = [f"{count:,}".replace(",", ".") + f" vụ\n({percent:.2f}%)".replace(".", ",")
              for count, percent in zip(counts, percentages)]
    ax.bar_label(bars, labels=labels, padding=6, fontsize=11)
    ax.set(title="Phân bố mức độ nghiêm trọng trên Train (2021–2023)",
           xlabel="Mức độ nghiêm trọng (severity)", ylabel="Số lượng vụ tai nạn",
           ylim=(0, float(counts.max()) * 1.24))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{value:,.0f}".replace(",", ".")))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#cbd5e1", alpha=0.5, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.5, 0.025, "Nguồn: data/processed/huanluyen.csv · Số lượng và tỷ lệ trên toàn bộ Train, không lấy mẫu lại.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return _save(fig, Path(path))


def load_fatal_error_counts(metrics_dir):
    """TP/FN/FP của Fatal theo góc nhìn one-vs-rest từ Confusion Matrix Test."""
    counts = {}
    actual_counts = None
    for role in ("macro_f1", "fatal_recall"):
        path = Path(metrics_dir) / artifact_name(f"confusion_matrix_test_{role}.csv")
        matrix = pd.read_csv(path, index_col=0)
        values = matrix.to_numpy(dtype=float)
        if (list(matrix.index) != list(CLASSES) or list(matrix.columns) != list(CLASSES)
                or not np.isfinite(values).all() or (values < 0).any()
                or not np.equal(values, np.floor(values)).all()):
            raise ValueError(f"Confusion Matrix không hợp lệ: {role}.")
        if actual_counts is not None and not np.array_equal(actual_counts, values.sum(axis=1)):
            raise ValueError("Hai Confusion Matrix phải có cùng số lượng nhãn thực tế.")
        actual_counts = values.sum(axis=1)
        tp = int(matrix.loc["Fatal", "Fatal"])
        counts[role] = [tp, int(matrix.loc["Fatal"].sum()) - tp,
                        int(matrix["Fatal"].sum()) - tp]
    return pd.DataFrame(counts, index=["Đúng Fatal (TP)", "Bỏ sót Fatal (FN)", "Nhầm thành Fatal (FP)"])


def plot_fatal_errors(counts, path):
    """Tách số nhận diện đúng, bỏ sót và báo nhầm; không cộng các nhóm thành tổng Test."""
    fig, ax = plt.subplots(figsize=(10.5, 6.3))
    x, width = np.arange(len(counts)), 0.34
    for offset, role, label, color in (
        (-width / 2, "macro_f1", "Macro F1", "#d97706"),
        (width / 2, "fatal_recall", "Fatal-aware (ngưỡng Fatal = 0.20)", "#0f766e"),
    ):
        bars = ax.bar(x + offset, counts[role], width, label=label, color=color)
        ax.bar_label(bars, labels=[f"{value:,}".replace(",", ".") for value in counts[role]],
                     padding=5, fontsize=11)
    ax.set_xticks(x, counts.index)
    ax.set(title="Nhận diện và sai sót ở lớp Fatal trên Test 2025",
           xlabel="Nhóm kết quả phân loại Fatal", ylabel="Số lượng vụ tai nạn",
           ylim=(0, float(counts.to_numpy().max()) * 1.28))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{value:,.0f}".replace(",", ".")))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#cbd5e1", alpha=0.5, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.text(0.5, 0.06, "FN: Fatal bị nhầm thành Slight/Serious · FP: Slight/Serious bị nhầm thành Fatal.",
             ha="center", fontsize=9)
    fig.text(0.5, 0.025, "Nguồn: Confusion Matrix Test đã lưu · TP + FN = số Fatal thực tế; TP + FP = số dự đoán Fatal.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    return _save(fig, Path(path))


def _load_validation_results(metrics_dir):
    configs = pd.read_csv(metrics_dir / artifact_name("cau_hinh_validation.csv"))
    thresholds = pd.read_csv(metrics_dir / artifact_name("nguong_fatal_validation.csv"))
    validation = pd.read_csv(metrics_dir / artifact_name("danh_gia_validation.csv")).set_index("model_role").loc[list(ROLES)]
    order = thresholds.loc[thresholds.candidate_id.ne("baseline"), "candidate_id"].drop_duplicates().tolist()
    if len(order) != 25 or configs.candidate_id.duplicated().any():
        raise ValueError("Cần đủ 25 cấu hình duy nhất và baseline trong CSV thực nghiệm.")
    if set(configs.candidate_id) != set(order) | {"baseline"}:
        raise ValueError("Danh sách cấu hình không khớp giữa hai CSV Validation.")
    if thresholds.duplicated(["candidate_id", "fatal_threshold"]).any():
        raise ValueError("Có kết quả ngưỡng bị trùng.")
    for _, group in thresholds.groupby("candidate_id"):
        if set(group.fatal_threshold) != {0.05, 0.10, 0.15, 0.20, 0.25, 0.30}:
            raise ValueError("Thiếu kết quả quét ngưỡng Fatal.")
    return configs, thresholds, validation, order


def _plot_threshold_metrics(thresholds, validation, figures_dir):
    selected = [thresholds.loc[thresholds.candidate_id.eq(row.candidate_id)].sort_values("fatal_threshold")
                for _, row in validation.iterrows()]
    outputs = []
    for metric, ylabel in METRIC_LABELS.items():
        fig, ax = plt.subplots(figsize=(9, 5.2))
        for group, label, color, marker in zip(selected, ROLE_LABELS, COLORS, ("o", "s", "^")):
            ax.plot(group.fatal_threshold, group[metric], marker=marker, color=color, label=label, linewidth=1.8)
        threshold = float(validation.loc["fatal_recall", "fatal_threshold"])
        ax.axvline(threshold, color=COLORS[2], linestyle=":", linewidth=1.1,
                   label=f"Ngưỡng đã chọn: {threshold:.2f}".replace(".", ","))
        _style(ax, f"{ylabel} theo ngưỡng dự đoán Fatal\nTập kiểm định (Validation)", "Ngưỡng dự đoán lớp tử vong", ylabel)
        maximum = max(float(group[metric].max()) for group in selected)
        ax.set_ylim(0, min(1, max(0.05, maximum * 1.15)))
        ax.set_xticks(sorted(thresholds.fatal_threshold.unique()))
        ax.legend(fontsize=9, loc="best")
        fig.tight_layout()
        outputs.append(_save(fig, figures_dir / artifact_name(f"{metric}_theo_nguong_fatal.png")))
    return outputs


def _plot_configuration_metrics(configs, order, figures_dir):
    ordered = configs.set_index("candidate_id").loc[order]
    outputs = []
    for metric in ("macro_f1", "fatal_recall"):
        fig, ax = plt.subplots(figsize=(12, 5.5))
        x = np.arange(1, 26)
        ax.plot(x, ordered[f"validation_{metric}"], marker="o", markersize=4.5,
                color=COLORS[1], label="25 cấu hình · dự đoán theo xác suất lớn nhất", linewidth=1.5)
        baseline = configs.loc[configs.candidate_id.eq("baseline"), f"validation_{metric}"].iloc[0]
        ax.axhline(baseline, color=COLORS[0], linestyle="--", label="Mức cơ sở")
        _style(ax, f"{METRIC_LABELS[metric]} theo 25 cấu hình thử nghiệm\nTập kiểm định (Validation)", "Mã cấu hình thử nghiệm", METRIC_LABELS[metric])
        values = ordered[f"validation_{metric}"]
        if metric == "macro_f1":
            ax.set_ylim(max(0, min(float(values.min()), baseline) - 0.02),
                        min(1, max(float(values.max()), baseline) + 0.02))
        else:
            ax.set_ylim(0, min(1, max(0.05, float(values.max()) * 1.15)))
        ax.set_xticks(x, [f"C{i:02d}" for i in x], fontsize=8)
        ax.set_xlim(0.5, 25.5)
        ax.legend(fontsize=9)
        note = "Thứ tự ghi trong CSV quét ngưỡng; đường nối giúp đối chiếu các cấu hình, không phải chuỗi thời gian."
        if metric == "macro_f1":
            note += "\nTrục tung thu hẹp theo phạm vi giá trị để thể hiện rõ chênh lệch."
        fig.text(0.5, 0.01, note, ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        outputs.append(_save(fig, figures_dir / artifact_name(f"{metric}_validation.png")))
    return outputs


def save_optimization_figures(metrics_dir, figures_dir, include_internal=False):
    metrics_dir, figures_dir = Path(metrics_dir), Path(figures_dir)
    configs, thresholds, validation, order = _load_validation_results(metrics_dir)
    outputs = _plot_threshold_metrics(thresholds, validation, figures_dir)
    if include_internal:
        outputs.extend(_plot_configuration_metrics(configs, order, figures_dir))
    outputs.append(save_selected_confusion(metrics_dir, figures_dir))
    model_path = ROOT / "models" / metrics_dir.name / "cayquyetdinhf1trungbinh.joblib"
    outputs.append(plot_main_feature_importance(
        model_path, validation.loc["macro_f1", "candidate_id"],
        figures_dir / "tamquantrongdactrungtop10.png",
    ))
    return outputs


def generate_figures(include_internal=False):
    metrics_dir = ROOT / "results" / "metrics" / "toiuucayquyetdinh"
    figures_dir = ROOT / "results" / "figures" / "toiuucayquyetdinh"
    return save_optimization_figures(metrics_dir, figures_dir, include_internal=include_internal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noi-bo", action="store_true", help="Vẽ thêm hai đồ thị phân tích 25 cấu hình.")
    args = parser.parse_args()
    for output in generate_figures(include_internal=args.noi_bo):
        print(output.relative_to(ROOT))
