"""Chạy thiết kế đã chốt trên Train/Validation, checkpoint sau từng lượt."""

import hashlib
import json
import platform
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import sparse
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.evaluation import evaluate_predictions
from src.preprocessing import LABELS
from .thietkethucnghiem import candidate_configs, feature_sets
from .tienxuly import build_pipeline, feature_mapping, prepare_selected

ROOT = Path(__file__).resolve().parents[2]
AREA = ROOT / "thucnghiemdecisiontree"
OUTPUT = AREA / "metrics/huanluyen"
MODELS = AREA / "models/huanluyen"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_joblib(value, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(value, temporary, compress=3)
    temporary.replace(path)


def save_table(frame, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(path)


def prediction_hash(predictions):
    return hashlib.sha256("\n".join(predictions).encode("utf-8")).hexdigest()


def check_rows(rows, schedule):
    for index, row in enumerate(rows):
        variant, config = schedule[index]
        assert row["trial_order"] == index + 1
        assert row["variant_id"] == variant["variant_id"]
        assert row["candidate_id"] == config["candidate_id"]
        assert json.loads(row["parameters"]) == config["parameters"]
        assert json.loads(row["features"]) == variant["features"]
        assert row["n_original_features"] == variant["n_original_features"]
        assert row["n_encoded_features"] == variant["n_encoded_features"]
        for key, value in config["parameters"].items():
            actual = json.loads(row[key]) if key == "class_weight" else row[key]
            assert actual == value
        assert row["split"] == "validation"
        metrics = [value for key, value in row.items() if key.startswith("validation_")
                   and not key.endswith(("count", "support"))]
        assert all(np.isfinite(value) and 0 <= value <= 1 for value in metrics)
        assert np.isclose(row["validation_macro_f1"], np.mean([
            row[f"validation_{label.lower()}_f1_score"] for label in LABELS]), atol=1e-12)
        assert row["decision_node_count"] + row["leaf_count"] == row["node_count"]
        assert row["node_count"] == 2 * row["leaf_count"] - 1
        assert np.isfinite(row["training_time_seconds"]) and row["training_time_seconds"] >= 0


def main():
    start = perf_counter()
    plan_path = AREA / "metrics/kehoachthucnghiem.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert plan["configurations"] == candidate_configs()
    sets = feature_sets()
    for saved, expected in zip(plan["variants"], sets):
        assert saved["variant_id"] == expected["variant_id"] and saved["features"] == expected["features"]
    assert plan["variant_order"] == [v["variant_id"] for v in plan["variants"]]
    assert plan["ranking_sha256"] == digest(AREA / "metrics/mdithuoctinh.csv")
    mapping = pd.read_csv(AREA / "metrics/anhxaphuongan.csv")
    schedule = [(variant, config) for variant in plan["variants"] for config in plan["configurations"]]
    assert len(schedule) == 126
    data_paths = [ROOT / "data/processed" / name for name in ["huanluyen.csv", "kiemdinh.csv"]]
    provenance_paths = [plan_path, AREA / "metrics/anhxaphuongan.csv", AREA / "metrics/mdithuoctinh.csv",
                        Path(__file__), AREA / "src/tienxuly.py", AREA / "src/thietkethucnghiem.py",
                        ROOT / "src/preprocessing.py", ROOT / "src/evaluation.py"]
    signature = dict(
        hashes={str(path.relative_to(ROOT)): digest(path) for path in data_paths + provenance_paths},
        versions=dict(python=sys.version, sklearn=sklearn.__version__, numpy=np.__version__,
                      pandas=pd.__version__, scipy=scipy.__version__, joblib=joblib.__version__),
        platform=platform.platform(), executable=sys.executable,
    )
    checkpoint = OUTPUT / "tientrinh.joblib"
    if checkpoint.exists():
        state = joblib.load(checkpoint)
        if state["signature"] != signature:
            if state["rows"] or state["best"]:
                raise ValueError("Dữ liệu, thiết kế, code hoặc môi trường đã đổi; không tiếp tục.")
            state["initialization_restart"] = "Sparse matrix assertion fixed before any classifier fit."
            state["signature"] = signature
            atomic_joblib(state, checkpoint)
    else:
        if any(folder.exists() and any(folder.iterdir()) for folder in [OUTPUT, MODELS]):
            raise FileExistsError("Thư mục có kết quả nhưng thiếu checkpoint; không ghi đè.")
        OUTPUT.mkdir(parents=True, exist_ok=True)
        MODELS.mkdir(parents=True, exist_ok=True)
        state = dict(signature=signature, rows=[], best={}, completed=False,
                     elapsed_seconds=0.0, started_utc=datetime.now(timezone.utc).isoformat())
        atomic_joblib(state, checkpoint)
    check_rows(state["rows"], schedule)
    if state["completed"]:
        print("Đã hoàn thành 126 lượt hợp lệ; không chạy lại.", flush=True)
        return
    train, validation = [pd.read_csv(path, dtype={"collision_id": "string"}) for path in data_paths]
    assert train.shape == (311349, 18) and validation.shape == (100927, 18)
    assert train.year.between(2021, 2023).all() and validation.year.eq(2024).all()
    for frame in [train, validation]:
        assert frame.collision_id.notna().all() and not frame.collision_id.duplicated().any()
        assert not frame.collision_id.str.strip().eq("").any()
        assert frame.severity.isin(LABELS).all() and set(frame.severity) == set(LABELS)
    assert not set(train.collision_id) & set(validation.collision_id)
    loaded_elapsed = state["elapsed_seconds"]
    for variant in plan["variants"]:
        remaining = [(index, config) for index, (v, config) in enumerate(schedule)
                     if v["variant_id"] == variant["variant_id"] and index >= len(state["rows"])]
        if not remaining:
            continue
        selected = variant["features"]
        assert not prepare_selected(train, selected).isna().all().any()
        preprocessing = build_pipeline(selected)
        train_matrix = preprocessing.fit_transform(train)
        validation_matrix = preprocessing.transform(validation)
        names = feature_mapping(preprocessing)
        expected = mapping.loc[mapping.variant_id.eq(variant["variant_id"])]
        assert names.encoded_feature.tolist() == expected.encoded_feature.tolist() == variant["encoded_features"]
        assert names.original_feature.tolist() == expected.original_feature.tolist()
        for frame, matrix in [(train, train_matrix), (validation, validation_matrix)]:
            values = matrix.data if sparse.issparse(matrix) else matrix
            assert matrix.shape == (len(frame), variant["n_encoded_features"]) and np.isfinite(values).all()
        for sample_matrix, sample_data in [(train_matrix[:3], train.iloc[:3]),
                                            (validation_matrix[-3:], validation.iloc[-3:])]:
            repeated = preprocessing.transform(sample_data)
            if sparse.issparse(sample_matrix):
                assert (sample_matrix != repeated).nnz == 0
            else:
                np.testing.assert_array_equal(sample_matrix, repeated)
        for index, config in remaining:
            try:
                classifier = DecisionTreeClassifier(**config["parameters"])
                fit_start = perf_counter()
                classifier.fit(train_matrix, train.severity)
                fit_seconds = perf_counter() - fit_start
                predictions = classifier.predict(validation_matrix)
                metrics, _ = evaluate_predictions(validation.severity, predictions, fit_seconds)
                tree = classifier.tree_
                root_index = int(tree.feature[0])
                row = dict(
                    trial_order=index+1, variant_id=variant["variant_id"], candidate_id=config["candidate_id"],
                    split="validation", n_original_features=len(selected), n_encoded_features=len(names),
                    features=json.dumps(selected), parameters=json.dumps(config["parameters"], sort_keys=True),
                    **{key: json.dumps(value, sort_keys=True) if key == "class_weight" else value
                       for key, value in config["parameters"].items()},
                    training_time_seconds=fit_seconds,
                    **{f"validation_{key}": value for key, value in metrics.items() if key != "training_time_seconds"},
                    tree_depth=int(classifier.get_depth()), node_count=int(tree.node_count),
                    decision_node_count=int(tree.node_count-classifier.get_n_leaves()),
                    leaf_count=int(classifier.get_n_leaves()),
                    root_feature=names.iloc[root_index].encoded_feature if root_index >= 0 else "leaf",
                    root_original_feature=names.iloc[root_index].original_feature if root_index >= 0 else "leaf",
                    root_threshold=float(tree.threshold[0]), prediction_sha256=prediction_hash(predictions),
                )
                check_rows(state["rows"] + [row], schedule)
                best = state["best"].get(variant["variant_id"])
                if best is None or row["validation_macro_f1"] > best["row"]["validation_macro_f1"]:
                    pipeline = Pipeline(preprocessing.steps + [("classifier", classifier)])
                    state["best"][variant["variant_id"]] = dict(row=row, pipeline=pipeline)
                state["rows"].append(row)
                state["elapsed_seconds"] = loaded_elapsed + perf_counter() - start
                atomic_joblib(state, checkpoint)
                save_table(pd.DataFrame(state["rows"]), OUTPUT / "ketquathucnghiem.csv")
                print(f"{index+1}/126 {variant['variant_id']} {config['candidate_id']} "
                      f"fit={fit_seconds:.2f}s Accuracy={metrics['accuracy']:.6f} "
                      f"MacroF1={metrics['macro_f1']:.6f} FatalF1={metrics['fatal_f1_score']:.6f} "
                      f"FatalRecall={metrics['fatal_recall']:.6f}", flush=True)
            except Exception:
                with (OUTPUT / "loithucnghiem.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(dict(trial_order=index+1, variant_id=variant["variant_id"],
                                                candidate_id=config["candidate_id"], error=traceback.format_exc()),
                                            ensure_ascii=False) + "\n")
                raise
        del train_matrix, validation_matrix
    assert len(state["rows"]) == 126
    check_rows(state["rows"], schedule)
    results = pd.DataFrame(state["rows"])
    assert results.groupby("variant_id").size().eq(42).all()
    assert not results.duplicated(["variant_id", "candidate_id"]).any()
    assert results[plan["future_result_fields"]].columns.size == len(plan["future_result_fields"])
    ranked = results.sort_values("validation_macro_f1", ascending=False, kind="stable").reset_index(drop=True)
    ranked.insert(0, "rank", np.arange(1, 127))
    save_table(ranked, OUTPUT / "xephangcauhinh.csv")
    save_table(ranked.head(10), OUTPUT / "top10tongthe.csv")
    best_rows = []
    for variant in plan["variants"]:
        name = variant["variant_id"]
        ordered = results.loc[results.variant_id.eq(name)].sort_values("validation_macro_f1", ascending=False, kind="stable")
        save_table(ordered.head(10), OUTPUT / f"top10{name}.csv")
        best = state["best"][name]
        assert best["row"]["candidate_id"] == ordered.iloc[0].candidate_id
        path = MODELS / f"cay{name}.joblib"
        if path.exists():
            restored = joblib.load(path)
            assert joblib.hash(restored) == joblib.hash(best["pipeline"])
        else:
            atomic_joblib(best["pipeline"], path)
            restored = joblib.load(path)
        before = best["pipeline"].predict(validation)
        after = restored.predict(validation)
        np.testing.assert_array_equal(before, after)
        assert prediction_hash(after) == best["row"]["prediction_sha256"]
        assert restored.named_steps["classifier"].get_params() == json.loads(best["row"]["parameters"]) | {
            key: value for key, value in restored.named_steps["classifier"].get_params().items()
            if key not in json.loads(best["row"]["parameters"])}
        best_rows.append(best["row"])
    save_table(pd.DataFrame(best_rows), OUTPUT / "sosanhphuongan.csv")
    for name, expected_hash in signature["hashes"].items():
        assert digest(ROOT / name) == expected_hash
    state["completed"] = True
    state["elapsed_seconds"] = loaded_elapsed + perf_counter() - start
    state["completed_utc"] = datetime.now(timezone.utc).isoformat()
    metadata = dict(signature=signature, completed=True, valid_trials=126,
                    elapsed_seconds=state["elapsed_seconds"], classifier_fit_seconds=float(results.training_time_seconds.sum()),
                    started_utc=state["started_utc"], completed_utc=state["completed_utc"],
                    selection_metric="validation_macro_f1", tie_rule="first in fixed trial order",
                    test_read=False, test_predicted=False, official_model_selected=False,
                    provisional_best=[dict(variant_id=row["variant_id"], candidate_id=row["candidate_id"],
                                           trial_order=row["trial_order"]) for row in best_rows],
                    plan=plan, model_hashes={path.name: digest(path) for path in MODELS.glob("*.joblib")})
    metadata["initialization_restart"] = state.get("initialization_restart")
    text = json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False)
    temporary = OUTPUT / "thongtinthucnghiem.json.tmp"
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(OUTPUT / "thongtinthucnghiem.json")
    atomic_joblib(state, checkpoint)
    print("COMPLETE", json.dumps({key: metadata[key] for key in ["valid_trials", "elapsed_seconds", "classifier_fit_seconds", "provisional_best"]}), flush=True)
    print("BEST\n"+pd.DataFrame(best_rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
