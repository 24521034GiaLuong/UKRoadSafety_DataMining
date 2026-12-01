"""Hai đường Fatal theo tháng từ Test thật và Decision Tree Fatal-aware đã lưu.

Chạy: python -m src.fataltheothang. Chỉ inference; không fit hoặc ghi artifacts cũ.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd

from src.dudoancayquyetdinh import DEFAULT_MODEL, load_model, predict_severity
from src.preprocessing import LABELS, split_features_target


ROOT = Path(__file__).resolve().parent.parent
TEST_PATH = ROOT / "data/processed/kiemtra.csv"
OUTPUT_PATH = ROOT / "results/figures/toiuucayquyetdinh/fatalthuctevadudoantheothang2025.png"


def plot_monthly_fatal(test_path=TEST_PATH, model_path=DEFAULT_MODEL, output_path=OUTPUT_PATH):
    """Đếm mọi nhãn dự đoán Fatal (TP + FP), không chỉ các vụ đúng Fatal."""
    test = pd.read_csv(test_path, dtype={"collision_id": "string"})
    if test.empty or not pd.to_numeric(test["year"], errors="raise").eq(2025).all():
        raise ValueError("Cần tập Test thực tế năm 2025, không rỗng.")
    ids = test["collision_id"]
    if ids.isna().any() or ids.str.strip().eq("").any() or ids.duplicated().any():
        raise ValueError("collision_id phải có giá trị và duy nhất cho từng vụ.")
    months = pd.to_numeric(test["month"], errors="raise")
    if (months.isna().any() or not months.between(1, 12).all()
            or not months.mod(1).eq(0).all() or set(months) != set(range(1, 13))):
        raise ValueError("Test phải có tháng hợp lệ và dữ liệu thật đủ 12 tháng.")
    features, truth = split_features_target(test)
    pipeline, metadata = load_model(model_path)
    if (metadata["model_role"] != "fatal_recall"
            or metadata["decision_rule"] != "fatal_probability_threshold"
            or metadata["fatal_threshold"] != 0.20
            or metadata["threshold_selected_on"] != "validation"
            or metadata["test_used_for_selection"] is not False):
        raise ValueError("Cần Fatal-aware đã lưu, ngưỡng 0.20 chọn trên Validation.")
    predictions = predict_severity(pipeline, metadata, features)
    if len(predictions) != len(test) or not pd.Series(predictions).isin(LABELS).all():
        raise ValueError("Nhãn dự đoán không hợp lệ hoặc không khớp số vụ Test.")

    monthly = pd.DataFrame({
        "month": months.astype(int),
        "actual_fatal": truth.eq("Fatal").to_numpy(),
        "predicted_fatal": np.asarray(predictions) == "Fatal",
    }).groupby("month")[["actual_fatal", "predicted_fatal"]].sum().reindex(range(1, 13))
    monthly = monthly.astype(int)
    assert monthly["actual_fatal"].sum() == truth.eq("Fatal").sum()
    assert monthly["predicted_fatal"].sum() == (np.asarray(predictions) == "Fatal").sum()

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11}):
        fig, ax = plt.subplots(figsize=(11, 6.3))
        ax.plot(monthly.index, monthly["actual_fatal"], color="#2563eb",
                marker="o", linewidth=2, label="Fatal thực tế")
        ax.plot(monthly.index, monthly["predicted_fatal"], color="#0f766e",
                marker="s", linewidth=2, label="Fatal dự đoán")
        ax.set(title="Số vụ Fatal thực tế và dự đoán theo tháng năm 2025\n"
                     "Decision Tree Fatal-aware · Tập Test · Ngưỡng Fatal = 0,20",
               xlabel="Tháng năm 2025", ylabel="Số vụ tai nạn Fatal", ylim=(0, None))
        ax.set_xticks(range(1, 13))
        ax.set_xlim(0.7, 12.3)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_major_formatter(FuncFormatter(
            lambda value, position: f"{value:,.0f}".replace(",", ".")))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#cbd5e1", linewidth=0.7, alpha=0.55)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        fig.text(0.5, 0.045, "Nguồn: data/processed/kiemtra.csv và mô hình Fatal-aware đã lưu; chỉ inference.",
                 ha="center", fontsize=9, color="#475569")
        fig.text(0.5, 0.015, "Fatal thực tế = TP + FN; Fatal dự đoán = TP + FP trên cùng tập Test, theo tháng xảy ra vụ tai nạn.",
                 ha="center", fontsize=9, color="#475569")
        fig.tight_layout(rect=(0, 0.09, 1, 1))
        assert len(ax.lines) == 2
        for line in ax.lines:
            np.testing.assert_array_equal(line.get_xdata(), np.arange(1, 13))
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=200, facecolor="white")
        plt.close(fig)
    return monthly, output_path


if __name__ == "__main__":
    monthly_counts, figure_path = plot_monthly_fatal()
    print(monthly_counts.to_string())
    print(figure_path.relative_to(ROOT))
