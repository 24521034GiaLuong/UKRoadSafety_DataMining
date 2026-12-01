"""So sánh số lượng thực tế/dự đoán của hai Decision Tree trên Test 2025.

Chạy từ gốc repository: python -m src.sosanhthuctevadudoan
Chỉ inference bằng pipeline đã lưu; không huấn luyện hoặc ghi lại artifacts cũ.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.dudoancayquyetdinh import load_model, predict_severity
from src.preprocessing import LABELS, split_features_target


ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "results/figures/sosanhthuctevadudoan"
METRICS = ROOT / "results/metrics/toiuucayquyetdinh"
MODELS = ROOT / "models/toiuucayquyetdinh"
ACTUAL_COLOR = "#2563eb"
MACRO_COLOR = "#d97706"
FATAL_COLOR = "#0f766e"
SPECS = (
    ("macro_f1", "cayquyetdinhf1trungbinh", "matrannhamlankiemtraf1trungbinh.csv"),
    ("fatal_recall", "cayquyetdinhdobaophutuvong", "matrannhamlankiemtradobaophutuvong.csv"),
)


def number(value, signed=False):
    return format(int(value), "+,d" if signed else ",d").replace(",", ".")


def verified_counts():
    """Lấy số liệu thật và đối chiếu từng ô với hai Confusion Matrix Test."""
    if LABELS != ["Slight", "Serious", "Fatal"]:
        raise ValueError("Thứ tự nhãn phải là Slight, Serious, Fatal.")
    test = pd.read_csv(ROOT / "data/processed/kiemtra.csv", dtype={"collision_id": "string"})
    if test.empty or not pd.to_numeric(test["year"], errors="raise").eq(2025).all():
        raise ValueError("Cần đúng tập Test năm 2025, không rỗng.")
    ids = test["collision_id"]
    if ids.isna().any() or ids.str.strip().eq("").any() or ids.duplicated().any():
        raise ValueError("collision_id của Test thiếu hoặc trùng.")
    features, truth = split_features_target(test)
    actual = truth.value_counts().reindex(LABELS, fill_value=0).to_numpy(dtype=int)
    saved_metrics = pd.read_csv(METRICS / "danhgiakiemtra.csv").set_index("model_role")
    predicted = {}
    for role, model_name, matrix_name in SPECS:
        pipeline, metadata = load_model(MODELS / f"{model_name}.joblib")
        if metadata["model_role"] != role:
            raise ValueError(f"Sai vai trò model: {role}.")
        if role == "fatal_recall":
            if (metadata["decision_rule"] != "fatal_probability_threshold"
                    or metadata["fatal_threshold"] != 0.20):
                raise ValueError("Fatal-aware phải giữ nguyên ngưỡng Fatal 0.20.")
        elif metadata["decision_rule"] != "argmax" or metadata["fatal_threshold"] is not None:
            raise ValueError("Macro F1 phải dùng quy tắc argmax đã lưu.")
        selected = saved_metrics.loc[role]
        if (selected["split"] != "test"
                or selected["candidate_id"] != metadata["selected_config"]
                or selected["decision_rule"] != metadata["decision_rule"]):
            raise ValueError(f"Metadata không khớp kết quả Test: {role}.")
        if role == "fatal_recall" and selected["fatal_threshold"] != 0.20:
            raise ValueError("Ngưỡng Fatal trong kết quả Test phải là 0.20.")

        # Module dự đoán áp dụng chính xác quy tắc và ngưỡng trong metadata.
        predictions = predict_severity(pipeline, metadata, features)
        if len(predictions) != len(truth) or not pd.Series(predictions).isin(LABELS).all():
            raise ValueError(f"Predictions không hợp lệ: {role}.")
        computed = confusion_matrix(truth, predictions, labels=LABELS)
        saved = pd.read_csv(METRICS / matrix_name, index_col=0)
        if list(saved.index) != LABELS or list(saved.columns) != LABELS:
            raise ValueError(f"Sai thứ tự nhãn Confusion Matrix: {role}.")
        np.testing.assert_array_equal(computed, saved.to_numpy(), err_msg=f"Confusion Matrix {role}")
        counts = pd.Series(predictions).value_counts().reindex(LABELS, fill_value=0).to_numpy(dtype=int)
        np.testing.assert_array_equal(actual, computed.sum(axis=1))
        np.testing.assert_array_equal(counts, computed.sum(axis=0))
        if int(computed.sum()) != len(test) or int(counts.sum()) != len(test):
            raise ValueError(f"Tổng số vụ không khớp tập Test: {role}.")
        predicted[role] = counts
    return len(test), actual, predicted


def style(ax, ylabel):
    ax.set_xlabel("Mức độ nghiêm trọng (severity)", labelpad=10)
    ax.set_ylabel(ylabel, labelpad=10)
    ax.set_xticks(np.arange(3), LABELS)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, position: number(value)))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#cbd5e1", linewidth=0.7, alpha=0.55)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=8)
    ax.margins(x=0.12)


def save(fig, name):
    path = OUTPUT / name
    fig.savefig(path, dpi=240, facecolor="white")
    plt.close(fig)
    return path


def plot_counts(actual, predicted, total, model_label, color, filename, maximum):
    fig, ax = plt.subplots(figsize=(10.5, 6.3))
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.20, top=0.77)
    fig.suptitle(f"So sánh số lượng thực tế và dự đoán\nDecision Tree {model_label}",
                 fontsize=16, fontweight="bold", y=0.97)
    fig.text(0.5, 0.835, f"Tập Test năm 2025  •  {number(total)} vụ tai nạn", ha="center", color="#475569")
    x, width = np.arange(3), 0.34
    for offset, values, label, bar_color in (
        (-width / 2, actual, "Thực tế", ACTUAL_COLOR),
        (width / 2, predicted, "Dự đoán", color),
    ):
        bars = ax.bar(x + offset, values, width, label=label, color=bar_color)
        ax.bar_label(bars, labels=[number(value) for value in values], padding=5, fontsize=11)
    style(ax, "Số lượng vụ tai nạn")
    ax.set_ylim(0, maximum * 1.20)
    ax.legend(loc="upper right", frameon=False, ncol=2)
    fig.text(0.5, 0.055, "Nguồn: Test 2025 và pipeline đã lưu; khớp từng ô Confusion Matrix Test.",
             ha="center", fontsize=10, color="#475569")
    return save(fig, filename)


def plot_differences(actual, predicted, total):
    fig, ax = plt.subplots(figsize=(10.5, 6.3))
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.22, top=0.77)
    fig.suptitle("Chênh lệch số lượng dự đoán so với thực tế\nHai mô hình Decision Tree đã tối ưu",
                 fontsize=16, fontweight="bold", y=0.97)
    fig.text(0.5, 0.835, f"Tập Test năm 2025  •  {number(total)} vụ tai nạn", ha="center", color="#475569")
    x, width = np.arange(3), 0.34
    differences = []
    for offset, role, label, color in (
        (-width / 2, "macro_f1", "Macro F1", MACRO_COLOR),
        (width / 2, "fatal_recall", "Fatal-aware (ngưỡng Fatal = 0.20)", FATAL_COLOR),
    ):
        values = predicted[role] - actual
        if int(values.sum()) != 0:
            raise ValueError("Tổng chênh lệch ba lớp phải bằng 0.")
        differences.extend(values.tolist())
        bars = ax.bar(x + offset, values, width, label=label, color=color)
        ax.bar_label(bars, labels=[number(value, signed=True) for value in values], padding=5, fontsize=11)
    style(ax, "Chênh lệch số vụ (Dự đoán − Thực tế)")
    ax.axhline(0, color="#334155", linewidth=1)
    span = max(abs(value) for value in differences)
    ax.set_ylim(min(0, min(differences)) - span * 0.25, max(0, max(differences)) + span * 0.30)
    ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=10)
    fig.text(0.5, 0.075, "Dương (+): dự đoán nhiều hơn thực tế  •  Âm (−): dự đoán ít hơn thực tế",
             ha="center", fontsize=10, color="#475569")
    fig.text(0.5, 0.035, "Nguồn: Test 2025 và pipeline đã lưu; khớp từng ô Confusion Matrix Test.",
             ha="center", fontsize=10, color="#475569")
    return save(fig, "chenhlechsoluongdudoan.png")


def main():
    total, actual, predicted = verified_counts()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.labelsize": 11})
    maximum = max(int(actual.max()), *(int(values.max()) for values in predicted.values()))
    outputs = [
        plot_counts(actual, predicted["macro_f1"], total, "Macro F1", MACRO_COLOR,
                    "sosanhthuctevadudoanmacro.png", maximum),
        plot_counts(actual, predicted["fatal_recall"], total, "Fatal-aware (ngưỡng Fatal = 0.20)", FATAL_COLOR,
                    "sosanhthuctevadudoanfatalaware.png", maximum),
        plot_differences(actual, predicted, total),
    ]
    print(f"Test 2025: {total} vụ; thứ tự nhãn: {LABELS}")
    print(f"Thực tế: {actual.tolist()}")
    for role, counts in predicted.items():
        print(f"{role}: dự đoán={counts.tolist()}; chênh lệch={(counts - actual).tolist()}; tổng={counts.sum()}")
    print("PASS: cả hai Confusion Matrix khớp từng ô, tổng hàng và tổng cột.")
    for path in outputs:
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
