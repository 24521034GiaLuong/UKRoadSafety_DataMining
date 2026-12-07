"""Đánh giá pipeline chính thức đã cố định, không huấn luyện hoặc đổi ngưỡng."""

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import confusion_matrix, precision_score, recall_score

from src.evaluation import evaluate_predictions
from src.preprocessing import LABELS
from .tienxuly import feature_mapping, required_inputs

ROOT = Path(__file__).resolve().parents[2]
AREA = ROOT / "thucnghiemdecisiontree"
OUTPUT = AREA / "metrics/danhgia"
FEATURES = ["speed_limit", "number_of_vehicles", "hour", "road_type", "light"]
SPLITS = [("train", "huanluyen.csv", 311349, 2021, 2023),
          ("validation", "kiemdinh.csv", 100927, 2024, 2024),
          ("test", "kiemtra.csv", 101525, 2025, 2025)]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prediction_hash(predictions):
    return hashlib.sha256("\n".join(predictions).encode("utf-8")).hexdigest()


def json_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def count_comparison(actual, predicted, month=None):
    rows = []
    for label in LABELS:
        observed, inferred = int(actual.eq(label).sum()), int(predicted.eq(label).sum())
        difference = inferred - observed
        rows.append(dict(label=label, actual_count=observed, predicted_count=inferred,
                         difference_count=difference, absolute_difference_count=abs(difference),
                         difference_percent=100 * difference / observed if observed else None,
                         absolute_difference_percent=100 * abs(difference) / observed if observed else None,
                         **({"year": 2025, "month": month} if month is not None else {})))
    return rows


def main():
    start = perf_counter()
    if OUTPUT.exists():
        raise FileExistsError(f"Không ghi đè thư mục đánh giá đã tồn tại: {OUTPUT}")
    model_path, metadata_path = [AREA / "models" / name for name in
                                 ["cayquyetdinh.joblib", "cayquyetdinh.json"]]
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    original_hashes = {path: digest(path) for path in [model_path, metadata_path]}
    assert original_hashes[model_path] == metadata["model_sha256"]
    assert metadata["candidate_id"] == "C13" and metadata["variant_id"] == "thuoc5"
    assert metadata["original_features"] == FEATURES and metadata["label_order"] == LABELS
    expected = dict(criterion="entropy", max_depth=10, min_samples_split=50,
                    min_samples_leaf=20, class_weight={"Slight": 1, "Serious": 3, "Fatal": 15},
                    ccp_alpha=0, random_state=42, splitter="best", max_features=None)
    pipeline = joblib.load(model_path)
    classifier = pipeline.named_steps["classifier"]
    assert classifier.get_params() == metadata["classifier_parameters"]
    assert all(classifier.get_params()[key] == value for key, value in expected.items())
    assert list(pipeline.named_steps) == ["prepare", "preprocessor", "classifier"]
    assert list(pipeline.named_steps["prepare"].func.keywords["features"]) == FEATURES
    assert required_inputs(FEATURES) == FEATURES
    mapping = feature_mapping(pipeline)
    assert len(mapping) == classifier.n_features_in_ == 15
    assert mapping.to_dict("records") == metadata["feature_mapping"]
    assert mapping.encoded_feature.tolist() == metadata["encoded_features"]
    classes = classifier.classes_.tolist()
    assert classes == metadata["probability_column_order"] == ["Fatal", "Serious", "Slight"]
    experiment = pd.read_csv(AREA / "metrics/huanluyen/ketquathucnghiem.csv",
                             keep_default_na=False)
    winner = experiment.loc[experiment.variant_id.eq("thuoc5") & experiment.candidate_id.eq("C13")]
    assert len(winner) == 1
    winner = winner.iloc[0]
    assert json.loads(winner.parameters) == expected
    for name, expected_hash in metadata["original_experiment_provenance"]["hashes"].items():
        assert digest(ROOT / name) == expected_hash, name
    summary, per_class, matrices, normalized, fatal_rows = [], [], [], [], []
    predictions, input_hashes, checks = {}, {}, {}
    seen_ids = set()
    validation_differences = {}
    for split, filename, expected_rows, first_year, last_year in SPLITS:
        path = ROOT / "data/processed" / filename
        input_hashes[path.relative_to(ROOT).as_posix()] = digest(path)
        data = pd.read_csv(path, dtype={"collision_id": "string"})
        assert data.shape == (expected_rows, 18)
        assert data.year.between(first_year, last_year).all()
        assert data.month.between(1, 12).all() and data.month.mod(1).eq(0).all()
        assert data.collision_id.notna().all() and not data.collision_id.str.strip().eq("").any()
        assert not data.collision_id.duplicated().any()
        ids = set(data.collision_id)
        assert not ids & seen_ids
        seen_ids.update(ids)
        assert data.severity.isin(LABELS).all() and set(data.severity) == set(LABELS)
        x, actual = data[FEATURES].copy(), data.severity
        predicted, probabilities = pipeline.predict(x), pipeline.predict_proba(x)
        assert len(predicted) == expected_rows and probabilities.shape == (expected_rows, 3)
        assert np.isfinite(probabilities).all() and ((probabilities >= 0) & (probabilities <= 1)).all()
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(predicted, classifier.classes_[probabilities.argmax(axis=1)])
        assert set(predicted) <= set(LABELS)
        metrics, _ = evaluate_predictions(actual, predicted, metadata["original_classifier_fit_seconds"])
        metrics.pop("training_time_seconds")
        metrics["weighted_precision"] = precision_score(actual, predicted, labels=LABELS,
                                                        average="weighted", zero_division=0)
        metrics["weighted_recall"] = recall_score(actual, predicted, labels=LABELS,
                                                  average="weighted", zero_division=0)
        cm = confusion_matrix(actual, predicted, labels=LABELS)
        support, predicted_counts = cm.sum(axis=1), cm.sum(axis=0)
        cm_normalized = cm / support[:, None]
        assert int(cm.sum()) == expected_rows
        np.testing.assert_array_equal(support, actual.value_counts().reindex(LABELS).to_numpy())
        np.testing.assert_array_equal(predicted_counts, pd.Series(predicted).value_counts().reindex(LABELS, fill_value=0).to_numpy())
        assert int(cm.trace()) == int(np.sum(predicted == actual.to_numpy()))
        assert abs(cm.trace() / expected_rows - metrics["accuracy"]) < 1e-15
        assert abs(metrics["weighted_recall"] - metrics["accuracy"]) < 1e-15
        assert abs(metrics["macro_f1"] - np.mean([metrics[label.lower() + "_f1_score"] for label in LABELS])) < 1e-15
        overall_names = ["accuracy", "macro_precision", "macro_recall", "macro_f1",
                         "weighted_precision", "weighted_recall", "weighted_f1"]
        summary.append(dict(split=split, n_samples=expected_rows,
                            **{key: metrics[key] for key in overall_names}))
        for index, label in enumerate(LABELS):
            tp = int(cm[index, index])
            fn, fp = int(support[index]) - tp, int(predicted_counts[index]) - tp
            tn = expected_rows - tp - fn - fp
            row = dict(split=split, label=label, precision=metrics[label.lower() + "_precision"],
                       recall=metrics[label.lower() + "_recall"], f1_score=metrics[label.lower() + "_f1_score"],
                       support=int(support[index]), true_positive=tp, true_negative=tn,
                       false_positive=fp, false_negative=fn)
            assert tp + tn + fp + fn == expected_rows
            assert abs(row["recall"] - cm_normalized[index, index]) < 1e-15
            assert abs(row["precision"] - (tp / (tp + fp) if tp + fp else 0)) < 1e-15
            assert abs(row["f1_score"] - (2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0)) < 1e-15
            per_class.append(row)
            matrices.append(dict(split=split, actual_label=label, **dict(zip(LABELS, cm[index].tolist()))))
            normalized.append(dict(split=split, actual_label=label, **dict(zip(LABELS, cm_normalized[index].tolist()))))
        for key, value in metrics.items():
            assert np.isfinite(value) and value >= 0
            if not key.endswith(("count", "support")):
                assert value <= 1
        fatal = per_class[-1]
        fatal_rows.append(dict(split=split, actual_fatal=int(support[2]), predicted_fatal=int(predicted_counts[2]),
                               true_positive=fatal["true_positive"], fatal_as_serious=int(cm[2, 1]),
                               fatal_as_slight=int(cm[2, 0]), false_positive=fatal["false_positive"],
                               false_negative=fatal["false_negative"], precision=fatal["precision"],
                               recall=fatal["recall"], f1_score=fatal["f1_score"],
                               missed_fatal_rate=fatal["false_negative"] / fatal["support"]))
        result = data[["collision_id", "year", "month"]].copy()
        result["severity_actual"], result["severity_predicted"] = actual.to_numpy(), predicted
        for label in LABELS:
            result["probability_" + label.lower()] = probabilities[:, classes.index(label)]
        result["correct"] = actual.to_numpy() == predicted
        assert result.collision_id.equals(data.collision_id)
        predictions[split] = result
        if split == "validation":
            for key, value in metadata["validation_metrics"].items():
                validation_differences[key] = abs(float(metrics[key]) - float(value))
                assert validation_differences[key] == 0, key
                assert abs(float(metrics[key]) - float(winner["validation_" + key])) < 1e-14, key
            assert prediction_hash(predicted) == winner.prediction_sha256
            assert prediction_hash(predicted) == metadata["verification"]["validation_prediction_sha256"]
        checks[split] = dict(rows=expected_rows, source_shape=list(data.shape), years=[first_year, last_year],
                             identifiers_valid=True, source_row_alignment=True, probabilities_valid=True,
                             prediction_matches_argmax=True, confusion_matrix_valid=True,
                             maximum_probability_sum_error=float(np.abs(probabilities.sum(axis=1) - 1).max()),
                             prediction_sha256=prediction_hash(predicted))
        print(f"CHECKED {split}: n={expected_rows}, Accuracy={metrics['accuracy']:.9f}, MacroF1={metrics['macro_f1']:.9f}", flush=True)
    totals = pd.DataFrame(summary)
    label_table = pd.DataFrame(per_class)
    gap_metrics = ["accuracy", "macro_f1", "weighted_f1"]
    gaps = []
    for left, right in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        for metric in gap_metrics:
            lv, rv = [float(totals.loc[totals.split.eq(split), metric].iloc[0]) for split in [left, right]]
            gaps.append(dict(comparison=f"{left}-{right}", metric=metric, left_value=lv, right_value=rv, difference=lv-rv))
        for label in LABELS:
            lv, rv = [float(label_table.loc[label_table.split.eq(split) & label_table.label.eq(label), "f1_score"].iloc[0]) for split in [left, right]]
            gaps.append(dict(comparison=f"{left}-{right}", metric=f"{label.lower()}_f1", left_value=lv, right_value=rv, difference=lv-rv))
    test = predictions["test"]
    comparison = pd.DataFrame(count_comparison(test.severity_actual, test.severity_predicted))
    monthly = pd.DataFrame([row for month in range(1, 13)
                            for row in count_comparison(test.loc[test.month.eq(month), "severity_actual"],
                                                        test.loc[test.month.eq(month), "severity_predicted"], month)])
    assert len(monthly) == 36 and int(monthly.actual_count.sum()) == int(monthly.predicted_count.sum()) == len(test)
    for label in LABELS:
        annual = comparison.loc[comparison.label.eq(label)].iloc[0]
        for key in ["actual_count", "predicted_count"]:
            assert int(monthly.loc[monthly.label.eq(label), key].sum()) == int(annual[key])
    for month in range(1, 13):
        subset = monthly.loc[monthly.month.eq(month)]
        assert int(subset.actual_count.sum()) == int(subset.predicted_count.sum()) == int(test.month.eq(month).sum())
    tables = {"tonghopchiso.csv": totals, "chisotheolop.csv": label_table,
              "matrannhamlan.csv": pd.DataFrame(matrices), "matrannhamlanchuanhoa.csv": pd.DataFrame(normalized),
              "chenhlechchiso.csv": pd.DataFrame(gaps), "phantichfatal.csv": pd.DataFrame(fatal_rows),
              "thuctevadudoan.csv": comparison, "thuctevadudoantheothang.csv": monthly}
    tables.update({f"dudoan{split}.csv": frame for split, frame in predictions.items()})
    assert all(digest(path) == expected_hash for path, expected_hash in original_hashes.items())
    for path, expected_hash in input_hashes.items():
        assert digest(ROOT / path) == expected_hash
    OUTPUT.mkdir()
    for name, frame in tables.items():
        with (OUTPUT / name).open("x", encoding="utf-8-sig", newline="") as stream:
            frame.to_csv(stream, index=False)
        stored = pd.read_csv(OUTPUT / name, dtype={"collision_id": "string"})
        pd.testing.assert_frame_equal(stored, frame, check_dtype=False, check_exact=False, rtol=0, atol=1e-14)
        if name.startswith("dudoan"):
            split = name.removeprefix("dudoan").removesuffix(".csv")
            matrix = confusion_matrix(stored.severity_actual, stored.severity_predicted, labels=LABELS)
            np.testing.assert_array_equal(matrix, pd.DataFrame(matrices).query("split == @split")[LABELS].to_numpy())
    information = dict(
        completed=True, step=9, created_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=perf_counter()-start,
        model_path=model_path.relative_to(ROOT).as_posix(), model_sha256_before=original_hashes[model_path],
        model_sha256_after=digest(model_path), metadata_sha256=original_hashes[metadata_path],
        official_variant="thuoc5", candidate_id="C13", original_features=FEATURES,
        encoded_features=metadata["encoded_features"], feature_mapping=metadata["feature_mapping"],
        classifier_parameters=classifier.get_params(), report_label_order=LABELS,
        classifier_class_order=classes, probability_mapping={label:classes.index(label) for label in LABELS},
        prediction_rule="Pipeline.predict; argmax predict_proba in classifier.classes_ order; default tie rule",
        probabilities_calibrated=False,
        probability_caveat="Xác suất từ cây sử dụng trọng số lớp, chưa hiệu chỉnh; không diễn giải như xác suất rủi ro đã hiệu chuẩn.",
        input_hashes=input_hashes, checks=checks, validation_metric_differences=validation_differences,
        classification_report_layout="chisotheolop.csv: Precision/Recall/F1/Support và TP/TN/FP/FN; tonghopchiso.csv: Accuracy, Macro và Weighted averages",
        confusion_matrix_layout="Rows: actual_label; columns: Slight, Serious, Fatal; normalization: actual row total",
        count_difference_definition="predicted_count - actual_count; difference_percent = 100*difference_count/actual_count; absolute fields use abs; undefined denominator stored as blank",
        temporal_interpretation="Tổng hợp kết quả phân loại các vụ đã quan sát theo tháng năm 2025; không phải dự báo tai nạn tương lai.",
        test_history="Lần đánh giá Test đầu tiên của mô hình chính thức mới theo quy trình này. Test 2025 đã từng được dùng trong các thực nghiệm cũ của dự án; không phải tập hoàn toàn chưa từng được xem xét.",
        versions=dict(python=sys.version, sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, joblib=joblib.__version__),
        platform=platform.platform(), script_sha256=digest(Path(__file__)),
        output_hashes={name:digest(OUTPUT/name) for name in tables},
        scope=dict(model_refitted=False, preprocessing_refitted=False, attributes_changed=False,
                   configuration_changed=False, fatal_threshold_changed=False, baseline=False,
                   test_used_for_selection=False, notebook_modified=False, tree_split_analysis=False),
    )
    with (OUTPUT / "thongtindanhgia.json").open("x", encoding="utf-8") as stream:
        json.dump(information, stream, ensure_ascii=False, indent=2, allow_nan=False, default=json_scalar)
        stream.write("\n")
    print("COMPLETE\n" + totals.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
