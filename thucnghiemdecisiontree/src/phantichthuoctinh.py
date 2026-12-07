"""Phân tích cây thăm dò trên Train và permutation trên Validation."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from scipy import sparse
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import LABELS, load_datasets
from .tienxuly import (
    EXPERIMENT_FEATURES, build_pipeline, feature_mapping, prepare_selected,
    preprocess_datasets, required_inputs,
)

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "thucnghiemdecisiontree"
CONFIG = dict(criterion="gini", max_depth=10, min_samples_split=50,
              min_samples_leaf=20, class_weight="balanced", random_state=42)
METRICS = ["slight_f1", "serious_f1", "fatal_f1", "macro_f1"]


def scores(truth, predictions):
    by_class = f1_score(truth, predictions, labels=LABELS, average=None,
                        zero_division=0)
    return np.r_[by_class, by_class.mean()]


def save_figures(mdi, permutation):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11,
                         "figure.facecolor": "white", "axes.facecolor": "white"}):
        fig, axes = plt.subplots(1, 3, figsize=(21, 8))
        for ax, count in zip(axes, [13, 10, 5]):
            group = mdi.head(count).iloc[::-1]
            bars = ax.barh(group.original_feature, group.importance, color="#2563eb")
            ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=10)
            ax.set(title=f"Top {count} thuộc tính", xlabel="MDI (tổng hợp từ Train)",
                   xlim=(0, float(mdi.importance.max()) * 1.25))
            ax.grid(axis="x", alpha=0.2)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle("MDI — cây Decision Tree thăm dò, 13 thuộc tính", fontsize=17)
        fig.text(0.5, 0.02, "Cùng thang X; Top 10/5 giữ điểm MDI gốc, không chuẩn hóa lại. Không diễn giải nhân quả.", ha="center")
        fig.tight_layout(rect=(0, 0.05, 1, 0.95))
        fig.savefig(OUTPUT / "figures/mdithuoctinh.png", dpi=300, facecolor="white")
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(23, 9))
        lower = min(0, float((permutation.importance_mean - permutation.importance_std).min()))
        upper = max(0, float((permutation.importance_mean + permutation.importance_std).max()))
        span = max(upper - lower, 1e-6)
        for ax, metric, label, color in zip(axes, METRICS[:3], LABELS,
                                            ["#2563eb", "#d97706", "#dc2626"]):
            group = permutation.loc[permutation.metric.eq(metric)].sort_values("importance_mean")
            ax.barh(group.feature, group.importance_mean, xerr=group.importance_std,
                    capsize=3, color=color, error_kw={"elinewidth": 1})
            ax.axvline(0, color="#334155", linewidth=1)
            ax.set(title=label, xlabel="F1 gốc − F1 sau hoán vị (mean ± SD)",
                   xlim=(lower - span * 0.05, upper + span * 0.08))
            ax.grid(axis="x", alpha=0.2)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle("Grouped Permutation Importance — Validation 2024", fontsize=17)
        fig.text(0.5, 0.035, "13 thuộc tính trước OHE · 10 lần/thuộc tính · seed 42 · SD với ddof=0 · Giữ giá trị âm", ha="center")
        fig.text(0.5, 0.01, "Hoán vị riêng biến dẫn xuất có thể phá vỡ quan hệ với biến nguồn; không diễn giải nhân quả.", ha="center")
        fig.tight_layout(rect=(0, 0.075, 1, 0.95))
        fig.savefig(OUTPUT / "figures/hoanvitheolop.png", dpi=300, facecolor="white")
        plt.close(fig)


def main():
    folders = [OUTPUT / name for name in ["metrics", "figures", "models"]]
    if any(folder.exists() and any(folder.iterdir()) for folder in folders):
        raise FileExistsError("Đã có kết quả; không ghi đè hoặc chạy lại thực nghiệm.")
    datasets = load_datasets()
    fingerprints = [pd.util.hash_pandas_object(frame, index=True).to_numpy().copy()
                    for frame in datasets]
    result = preprocess_datasets(datasets, EXPERIMENT_FEATURES)
    pipeline = result["pipeline"]
    preprocessor = pipeline.named_steps["preprocessor"]
    mapping = result["mapping"]
    assert len(mapping) == 48 and len(EXPERIMENT_FEATURES) == 13
    regeneration = []
    prepared_train = prepare_selected(datasets[0], EXPERIMENT_FEATURES)
    for column in ["season", "is_weekend", "is_rush_hour"]:
        old = datasets[0][column]
        new = prepared_train[column]
        equal = old.eq(new)
        regeneration.append(dict(feature=column, equal=int(equal.sum()),
                                 different=int((~equal).sum()), n=len(old)))
    for frame, labels, identity, matrix in zip(datasets, result["labels"],
                                              result["identities"], result["matrices"]):
        assert frame.index.equals(labels.index) and labels.equals(frame.severity)
        assert identity.equals(frame[["collision_id", "year"]])
        values = matrix.data if sparse.issparse(matrix) else matrix
        assert matrix.shape == (len(frame), 48) and np.isfinite(values).all()

    dependency_features = ["season", "is_weekend", "is_rush_hour"]
    dependency_data = datasets[0][required_inputs(dependency_features)].head(100)
    dependency_pipeline = build_pipeline(dependency_features)
    dependency_matrix = dependency_pipeline.fit_transform(dependency_data)
    dependency_mapping = feature_mapping(dependency_pipeline)
    assert set(dependency_mapping.original_feature) == set(dependency_features)
    assert not set(required_inputs(dependency_features)) & set(dependency_mapping.original_feature)
    try:
        dependency_pipeline.transform(dependency_data.drop(columns="month"))
    except ValueError:
        pass
    else:
        raise AssertionError("Phải yêu cầu cột nguồn cho biến dẫn xuất.")

    tree = DecisionTreeClassifier(**CONFIG)
    start = perf_counter()
    tree.fit(result["matrices"][0], result["labels"][0])
    fit_seconds = perf_counter() - start
    mapping["importance"] = tree.feature_importances_
    mapping["encoded_index"] = np.arange(len(mapping))
    mdi = mapping.groupby("original_feature", sort=False, as_index=False).importance.sum()
    mdi = mdi.sort_values("importance", ascending=False, kind="stable").reset_index(drop=True)
    mdi.insert(0, "rank", np.arange(1, len(mdi) + 1))
    assert np.isclose(mapping.importance.sum(), 1) and np.isclose(mdi.importance.sum(), 1)
    assert set(mdi.original_feature) == set(EXPERIMENT_FEATURES)

    prepared_validation = prepare_selected(datasets[1], EXPERIMENT_FEATURES)
    truth = result["labels"][1]
    original_predictions = tree.predict(result["matrices"][1])
    np.testing.assert_array_equal(original_predictions,
                                 tree.predict(preprocessor.transform(prepared_validation)))
    reference = scores(truth, original_predictions)
    fitted_before = joblib.hash((preprocessor, tree))
    rng = np.random.RandomState(42)
    rows = []
    for feature in EXPERIMENT_FEATURES:
        for repeat in range(1, 11):
            shuffled = prepared_validation.copy()
            shuffled[feature] = prepared_validation[feature].to_numpy()[rng.permutation(len(truth))]
            measured = scores(truth, tree.predict(preprocessor.transform(shuffled)))
            for metric, initial, changed in zip(METRICS, reference, measured):
                rows.append(dict(feature=feature, repeat=repeat, metric=metric,
                                 reference_f1=float(initial), permuted_f1=float(changed),
                                 importance=float(initial - changed), split="validation",
                                 year=2024, n_samples=len(truth), random_state=42))
        print("PERMUTATION", feature, "10/10", flush=True)
    assert fitted_before == joblib.hash((preprocessor, tree))
    raw = pd.DataFrame(rows)
    summary = raw.groupby(["feature", "metric"], sort=False).importance.agg(
        importance_mean="mean", importance_std=lambda x: x.std(ddof=0),
        n_repeats="size").reset_index()
    assert len(raw) == 520 and len(summary) == 52 and summary.n_repeats.eq(10).all()
    assert not raw.duplicated(["feature", "repeat", "metric"]).any()
    for feature in EXPERIMENT_FEATURES:
        group = raw.loc[raw.feature.eq(feature)].pivot(index="repeat", columns="metric", values="importance")
        np.testing.assert_allclose(group.macro_f1, group[METRICS[:3]].mean(axis=1), atol=1e-12)

    t = tree.tree_
    root = dict(feature=mapping.iloc[t.feature[0]].encoded_feature,
                threshold=float(t.threshold[0]), impurity=float(t.impurity[0]),
                n_samples=int(t.n_node_samples[0]), weighted_samples=float(t.weighted_n_node_samples[0]))
    metadata = dict(role="feature_analysis_probe", official_model=False,
                    parameters=tree.get_params(), fit_seconds=fit_seconds,
                    sklearn_version=sklearn.__version__, numpy_version=np.__version__,
                    pandas_version=pd.__version__, train_years=[2021, 2022, 2023],
                    permutation_split="validation", n_repeats=10, random_state=42,
                    standard_deviation_ddof=0, test_used_for_importance=False,
                    selected_features=EXPERIMENT_FEATURES,
                    required_raw_inputs=required_inputs(EXPERIMENT_FEATURES),
                    regeneration=regeneration,
                    rules=dict(season={"Spring":[3,4,5], "Summer":[6,7,8],
                                       "Autumn":[9,10,11], "Winter":[12,1,2]},
                               is_weekend=["Saturday", "Sunday"],
                               is_rush_hour=[7,8,9,16,17,18]),
                    rules_are_original_etl=False,
                    shapes=[list(x.shape) for x in result["matrices"]],
                    numeric_medians=dict(zip(preprocessor.transformers_[0][2],
                         preprocessor.named_transformers_["numeric"].named_steps["imputer"].statistics_.tolist())),
                    depth=int(tree.get_depth()), nodes=int(t.node_count), leaves=int(tree.get_n_leaves()),
                    decision_nodes=int(t.node_count-tree.get_n_leaves()), root=root,
                    validation_reference_f1=dict(zip(METRICS, reference.tolist())),
                    feature_selection_ranking="Train aggregated MDI, stable descending",
                    top10=mdi.original_feature.head(10).tolist(),
                    top5=mdi.original_feature.head(5).tolist(),
                    dependency_test=dict(features=dependency_features,
                                         required_inputs=required_inputs(dependency_features),
                                         output_shape=list(dependency_matrix.shape)),
                    fitted_state_unchanged_after_permutation=True)
    for frame, fingerprint in zip(datasets, fingerprints):
        np.testing.assert_array_equal(pd.util.hash_pandas_object(frame,index=True), fingerprint)
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
    for filename, table in [("mdimahoa.csv", mapping), ("mdithuoctinh.csv", mdi),
                            ("hoanvitunglan.csv", raw), ("hoanvitonghop.csv", summary)]:
        table.to_csv(OUTPUT / "metrics" / filename, index=False, encoding="utf-8-sig", mode="x")
    bundle = dict(preprocessing=pipeline, classifier=tree, metadata=metadata)
    model_path = OUTPUT / "models/caythamdo.joblib"
    joblib.dump(bundle, model_path, compress=3)
    restored = joblib.load(model_path)
    np.testing.assert_array_equal(original_predictions[:20], restored["classifier"].predict(
        restored["preprocessing"].transform(datasets[1].head(20))))
    metadata["model_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
    with (OUTPUT / "metrics/thongtinthamdo.json").open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2)
    save_figures(mdi, summary)
    print("METADATA", json.dumps(metadata, ensure_ascii=False), flush=True)
    print("MDI_48\n"+mapping.to_string(index=False), flush=True)
    print("MDI_13\n"+mdi.to_string(index=False), flush=True)
    print("PERMUTATION_SUMMARY\n"+summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
