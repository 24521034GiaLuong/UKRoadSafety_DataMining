"""Tái dựng cấu trúc và các phép chia của cây entropy chính thức trên Train."""

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy import sparse

from src.preprocessing import LABELS
from .tienxuly import feature_mapping

ROOT = Path(__file__).resolve().parents[2]
AREA = ROOT / "thucnghiemdecisiontree"
OUTPUT = AREA / "metrics/cautruccay"
FEATURE_TOLERANCE = np.float32(1e-7)
CHECK_TOLERANCE = 1e-12


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def entropy(weighted_counts):
    counts = np.asarray(weighted_counts, dtype=np.float64)
    probabilities = counts / counts.sum(axis=-1, keepdims=True)
    logs = np.zeros_like(probabilities)
    np.log2(probabilities, out=logs, where=probabilities > 0)
    return -(probabilities * logs).sum(axis=-1)


def reconstruct(matrix, encoded_labels, weights, mapping, node_id, root_weight,
                min_samples_split, min_samples_leaf):
    n = len(matrix)
    parent_raw = np.bincount(encoded_labels, minlength=3)
    parent_weighted = parent_raw * weights
    parent_entropy = float(entropy(parent_weighted))
    candidates, summaries = [], []
    for feature_index, feature in mapping.iterrows():
        values, inverse, group_sizes = np.unique(matrix[:, feature_index], return_inverse=True,
                                                 return_counts=True)
        group_counts = np.column_stack([
            np.bincount(inverse[encoded_labels == label], minlength=len(values)) for label in range(3)
        ])
        cumulative = group_counts.cumsum(axis=0)
        positions = np.flatnonzero(values[1:] > values[:-1] + FEATURE_TOLERANCE)
        local_rows = []
        for position in positions:
            lower, upper = float(values[position]), float(values[position + 1])
            threshold = lower / 2.0 + upper / 2.0
            left_raw, right_raw = cumulative[position], parent_raw - cumulative[position]
            left_weighted, right_weighted = left_raw * weights, right_raw * weights
            n_left, n_right = int(left_raw.sum()), int(right_raw.sum())
            w_left, w_right = float(left_weighted.sum()), float(right_weighted.sum())
            h_left, h_right = float(entropy(left_weighted)), float(entropy(right_weighted))
            after = (w_left * h_left + w_right * h_right) / parent_weighted.sum()
            gain = parent_entropy - after
            reasons = []
            if n < min_samples_split:
                reasons.append("min_samples_split")
            if n_left < min_samples_leaf:
                reasons.append("left_min_samples_leaf")
            if n_right < min_samples_leaf:
                reasons.append("right_min_samples_leaf")
            row = dict(node_id=node_id, feature_index=int(feature_index),
                       encoded_feature=feature.encoded_feature, original_feature=feature.original_feature,
                       lower_value=lower, upper_value=upper, threshold=threshold,
                       n_parent=n, n_left=n_left, n_right=n_right,
                       weight_parent=float(parent_weighted.sum()), weight_left=w_left, weight_right=w_right,
                       entropy_parent=parent_entropy, entropy_left=h_left, entropy_right=h_right,
                       entropy_after=after, information_gain=gain,
                       weighted_impurity_decrease=float(parent_weighted.sum() / root_weight * gain),
                       valid=not reasons, rejection_reasons=";".join(reasons),
                       left_raw_counts=json.dumps(left_raw.tolist()), right_raw_counts=json.dumps(right_raw.tolist()),
                       left_weighted_counts=json.dumps(left_weighted.tolist()), right_weighted_counts=json.dumps(right_weighted.tolist()))
            local_rows.append(row)
        valid_rows = [row for row in local_rows if row["valid"]]
        best = max(valid_rows, key=lambda row: row["information_gain"]) if valid_rows else None
        summaries.append(dict(node_id=node_id, feature_index=int(feature_index),
                              encoded_feature=feature.encoded_feature, original_feature=feature.original_feature,
                              distinct_values=len(values), sorted_values=json.dumps(values.tolist()),
                              adjacent_boundaries=max(0, len(values)-1), reconstructed_thresholds=len(positions),
                              skipped_close_boundaries=max(0, len(values)-1)-len(positions),
                              valid_thresholds=len(valid_rows), rejected_thresholds=len(local_rows)-len(valid_rows),
                              below_min_samples_split=sum("min_samples_split" in row["rejection_reasons"] for row in local_rows),
                              left_too_small=sum("left_min_samples_leaf" in row["rejection_reasons"] for row in local_rows),
                              right_too_small=sum("right_min_samples_leaf" in row["rejection_reasons"] for row in local_rows),
                              best_threshold=best["threshold"] if best else None,
                              best_information_gain=best["information_gain"] if best else None))
        candidates.extend(local_rows)
    candidates = pd.DataFrame(candidates)
    if not candidates.empty:
        order = candidates.loc[candidates.valid].sort_values("information_gain", ascending=False, kind="stable").index
        candidates["report_rank"] = pd.Series({index: rank for rank, index in enumerate(order, 1)}, dtype=float)
    return candidates, pd.DataFrame(summaries)


def main():
    start = perf_counter()
    if OUTPUT.exists():
        raise FileExistsError(f"Không ghi đè kết quả đã tồn tại: {OUTPUT}")
    model_path, metadata_path = [AREA / "models" / name for name in ["cayquyetdinh.joblib", "cayquyetdinh.json"]]
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    original_hashes = {model_path: digest(model_path), metadata_path: digest(metadata_path)}
    assert original_hashes[model_path] == metadata["model_sha256"]
    assert metadata["candidate_id"] == "C13" and metadata["variant_id"] == "thuoc5"
    pipeline = joblib.load(model_path)
    classifier = pipeline.named_steps["classifier"]
    tree = classifier.tree_
    parameters = classifier.get_params()
    assert parameters == metadata["classifier_parameters"]
    assert parameters["criterion"] == "entropy" and parameters["ccp_alpha"] == 0
    assert parameters["min_weight_fraction_leaf"] == 0 and parameters["monotonic_cst"] is None
    assert parameters["max_leaf_nodes"] is None and parameters["min_impurity_decrease"] == 0
    assert tree.node_count == 1165 and classifier.get_n_leaves() == 583 and classifier.get_depth() == 10
    assert list(pipeline.named_steps["prepare"].func.keywords["features"]) == metadata["original_features"]
    mapping = feature_mapping(pipeline)
    assert len(mapping) == 15 and mapping.to_dict("records") == metadata["feature_mapping"]
    classes = classifier.classes_.tolist()
    assert classes == ["Fatal", "Serious", "Slight"]
    class_weights = np.array([parameters["class_weight"][label] for label in classes], dtype=np.float64)
    train_path = ROOT / "data/processed/huanluyen.csv"
    train_hash = digest(train_path)
    recorded_train_hash = next(value for key, value in metadata["data_hashes"].items() if key.endswith("huanluyen.csv"))
    assert train_hash == recorded_train_hash
    train = pd.read_csv(train_path, dtype={"collision_id": "string"})
    assert train.shape == (311349, 18) and train.year.between(2021, 2023).all()
    assert train.collision_id.notna().all() and not train.collision_id.duplicated().any()
    assert train.severity.isin(classes).all()
    inputs = train[metadata["original_features"]]
    transformed = pipeline[:-1].transform(inputs)
    original_matrix_format = type(transformed).__name__
    matrix = np.asarray(transformed.toarray() if sparse.issparse(transformed) else transformed, dtype=np.float32)
    assert matrix.shape == (len(train), 15) and np.isfinite(matrix).all()
    class_index = {label: index for index, label in enumerate(classes)}
    encoded_labels = train.severity.map(class_index).to_numpy()
    indicator = (encoded_labels[:, None] == np.arange(3)).astype(np.int64)
    paths = classifier.decision_path(matrix)
    leaves = classifier.apply(matrix)
    raw_counts = np.asarray(paths.T @ indicator)
    weighted_counts = raw_counts * class_weights
    weighted_totals = weighted_counts.sum(axis=1)
    probabilities = weighted_counts / weighted_totals[:, None]
    entropies = entropy(weighted_counts)
    np.testing.assert_array_equal(raw_counts.sum(axis=1), tree.n_node_samples)
    np.testing.assert_allclose(weighted_totals, tree.weighted_n_node_samples, rtol=0, atol=CHECK_TOLERANCE)
    np.testing.assert_allclose(probabilities, tree.value[:, 0, :], rtol=0, atol=CHECK_TOLERANCE)
    np.testing.assert_allclose(entropies, tree.impurity, rtol=0, atol=CHECK_TOLERANCE)
    depths = np.zeros(tree.node_count, dtype=int)
    parents = np.full(tree.node_count, -1, dtype=int)
    is_leaf = tree.children_left == -1
    gains, decreases = np.zeros(tree.node_count), np.zeros(tree.node_count)
    for node in range(tree.node_count):
        if is_leaf[node]:
            assert tree.children_right[node] == -1
            continue
        left, right = int(tree.children_left[node]), int(tree.children_right[node])
        assert left >= 0 and right >= 0 and left != right
        depths[[left, right]], parents[[left, right]] = depths[node] + 1, node
        np.testing.assert_array_equal(raw_counts[left] + raw_counts[right], raw_counts[node])
        np.testing.assert_array_equal(weighted_counts[left] + weighted_counts[right], weighted_counts[node])
        gains[node] = entropies[node] - (weighted_totals[left] * entropies[left] + weighted_totals[right] * entropies[right]) / weighted_totals[node]
        decreases[node] = weighted_totals[node] / weighted_totals[0] * gains[node]
        assert gains[node] >= -CHECK_TOLERANCE
    assert depths.max() == 10 and is_leaf.sum() == 583 and (~is_leaf).sum() == 582
    assert len(np.unique(leaves)) == 583
    np.testing.assert_array_equal(np.bincount(leaves, minlength=tree.node_count)[is_leaf], tree.n_node_samples[is_leaf])
    minimum_split = max(parameters["min_samples_split"], 2 * parameters["min_samples_leaf"])
    chosen_nodes = [0, int(tree.children_left[0]), int(tree.children_right[0])]
    candidates, candidate_summaries, reconstructions = {}, [], []
    for node in chosen_nodes:
        indices = np.flatnonzero(paths[:, node].toarray().ravel())
        frame, summary = reconstruct(matrix[indices], encoded_labels[indices], class_weights, mapping,
                                     node, weighted_totals[0], minimum_split, parameters["min_samples_leaf"])
        selected = frame.feature_index.eq(tree.feature[node]) & frame.threshold.eq(tree.threshold[node])
        assert selected.sum() == 1
        frame["actual_tree_split"] = selected
        actual = frame.loc[selected].iloc[0]
        assert actual.valid and int(actual.n_left) == tree.n_node_samples[tree.children_left[node]]
        assert int(actual.n_right) == tree.n_node_samples[tree.children_right[node]]
        assert abs(actual.information_gain - gains[node]) < CHECK_TOLERANCE
        best = frame.loc[frame.valid].sort_values("information_gain", ascending=False, kind="stable").iloc[0]
        ties = frame.loc[frame.valid & frame.information_gain.sub(best.information_gain).abs().le(CHECK_TOLERANCE)]
        reconstructions.append(dict(node_id=node, samples=len(indices), features=15,
                                    candidates=len(frame), valid=int(frame.valid.sum()), rejected=int((~frame.valid).sum()),
                                    actual_encoded_feature=mapping.iloc[tree.feature[node]].encoded_feature,
                                    actual_threshold=float(tree.threshold[node]), actual_report_rank=int(actual.report_rank),
                                    actual_information_gain=float(actual.information_gain),
                                    best_reconstructed_information_gain=float(best.information_gain),
                                    actual_matches_best_within_tolerance=bool(abs(best.information_gain - actual.information_gain) <= CHECK_TOLERANCE),
                                    top_ties_within_tolerance=ties[["encoded_feature", "threshold", "information_gain"]].to_dict("records")))
        candidates[node] = frame
        candidate_summaries.append(summary)
        print(f"RECONSTRUCTED node={node}: {len(frame)} thresholds, {int(frame.valid.sum())} valid; chosen rank={int(actual.report_rank)}", flush=True)
    node_rows, stop_statistics = [], {}
    for node in range(tree.node_count):
        feature_index = int(tree.feature[node])
        row = dict(node_id=node, parent_id=int(parents[node]), depth=int(depths[node]), is_leaf=bool(is_leaf[node]),
                   n_samples=int(tree.n_node_samples[node]), weighted_n_samples=float(weighted_totals[node]),
                   entropy=float(tree.impurity[node]), reconstructed_entropy=float(entropies[node]),
                   predicted_label=classes[int(probabilities[node].argmax())],
                   feature_index=feature_index if not is_leaf[node] else None,
                   encoded_feature=mapping.iloc[feature_index].encoded_feature if not is_leaf[node] else None,
                   original_feature=mapping.iloc[feature_index].original_feature if not is_leaf[node] else None,
                   threshold=float(tree.threshold[node]) if not is_leaf[node] else None,
                   left_child=int(tree.children_left[node]), right_child=int(tree.children_right[node]),
                   information_gain=float(gains[node]) if not is_leaf[node] else None,
                   weighted_impurity_decrease=float(decreases[node]) if not is_leaf[node] else None)
        for label in LABELS:
            index = class_index[label]
            row.update({f"raw_{label.lower()}":int(raw_counts[node, index]),
                        f"weighted_{label.lower()}":float(weighted_counts[node, index]),
                        f"probability_{label.lower()}":float(probabilities[node, index])})
        if is_leaf[node]:
            indices = np.flatnonzero(leaves == node)
            leaf_candidates, _ = reconstruct(matrix[indices], encoded_labels[indices], class_weights, mapping,
                                              node, weighted_totals[0], minimum_split, parameters["min_samples_leaf"])
            reasons = []
            if depths[node] >= parameters["max_depth"]:
                reasons.append("max_depth_reached")
            if len(indices) < minimum_split:
                reasons.append("below_min_samples_split")
            if len(indices) < 2 * parameters["min_samples_leaf"]:
                reasons.append("below_two_min_samples_leaf")
            if np.count_nonzero(raw_counts[node]) == 1:
                reasons.append("pure_node")
            if entropies[node] <= np.finfo(np.float64).eps:
                reasons.append("entropy_at_or_below_epsilon")
            if leaf_candidates.empty:
                leaf_valid = 0
                leaf_valid_by_size = 0
                reasons.append("no_nonconstant_candidate_boundary")
            else:
                leaf_valid = int(leaf_candidates.valid.sum())
                size_ok = (leaf_candidates.n_left >= parameters["min_samples_leaf"]) & (leaf_candidates.n_right >= parameters["min_samples_leaf"])
                leaf_valid_by_size = int(size_ok.sum())
                if leaf_valid_by_size == 0:
                    reasons.append("no_threshold_satisfies_min_samples_leaf")
                elif len(indices) >= minimum_split and float(leaf_candidates.loc[leaf_candidates.valid, "weighted_impurity_decrease"].max()) + np.finfo(float).eps < parameters["min_impurity_decrease"]:
                    reasons.append("best_reconstructed_improvement_below_minimum")
            row.update(reconstructed_leaf_candidates=len(leaf_candidates), valid_leaf_candidates=leaf_valid,
                       leaf_size_valid_candidates=leaf_valid_by_size, satisfied_stop_conditions=";".join(reasons),
                       stop_condition_verified=bool(reasons))
            for reason in reasons:
                stop_statistics[reason] = stop_statistics.get(reason, 0) + 1
        node_rows.append(row)
    nodes = pd.DataFrame(node_rows)
    depth_rows = []
    for depth in range(11):
        subset = nodes.loc[nodes.depth.eq(depth)]
        leaf_subset = subset.loc[subset.is_leaf]
        depth_rows.append(dict(depth=depth, node_count=len(subset), decision_count=int((~subset.is_leaf).sum()),
                               leaf_count=len(leaf_subset), **{f"leaves_{label.lower()}":int(leaf_subset.predicted_label.eq(label).sum()) for label in LABELS}))
    predictions = pipeline.predict(inputs)
    np.testing.assert_array_equal(predictions, np.array(classes)[probabilities[leaves].argmax(axis=1)])
    assert hashlib.sha256("\n".join(predictions).encode("utf-8")).hexdigest() == json.loads((AREA/"metrics/danhgia/thongtindanhgia.json").read_text(encoding="utf-8"))["checks"]["train"]["prediction_sha256"]
    cases, path_rows = [], []
    for label in LABELS:
        sample = int(np.flatnonzero(predictions == label)[0])
        case_id = f"train_{label.lower()}"
        original = train.iloc[sample]
        actual_path = paths.indices[paths.indptr[sample]:paths.indptr[sample+1]].tolist()
        reconstructed_path, node, step = [], 0, 0
        while True:
            reconstructed_path.append(node)
            feature_index = int(tree.feature[node])
            branch = None if is_leaf[node] else ("left" if matrix[sample, feature_index] <= tree.threshold[node] else "right")
            next_node = None if is_leaf[node] else int(tree.children_left[node] if branch == "left" else tree.children_right[node])
            path_rows.append(dict(case_id=case_id, collision_id=original.collision_id, step=step, node_id=node,
                                  entropy=float(tree.impurity[node]), n_samples=int(tree.n_node_samples[node]),
                                  weighted_n_samples=float(weighted_totals[node]),
                                  encoded_feature=mapping.iloc[feature_index].encoded_feature if not is_leaf[node] else None,
                                  original_feature=mapping.iloc[feature_index].original_feature if not is_leaf[node] else None,
                                  sample_feature_value=float(matrix[sample, feature_index]) if not is_leaf[node] else None,
                                  threshold=float(tree.threshold[node]) if not is_leaf[node] else None,
                                  operator=None if is_leaf[node] else ("<=" if branch == "left" else ">"),
                                  branch=branch, next_node_id=next_node))
            if is_leaf[node]:
                break
            node, step = next_node, step+1
        assert reconstructed_path == actual_path and node == int(leaves[sample])
        predicted_probability = pipeline.predict_proba(inputs.iloc[[sample]])[0]
        np.testing.assert_allclose(predicted_probability, probabilities[node], rtol=0, atol=CHECK_TOLERANCE)
        np.testing.assert_array_equal(predicted_probability, classifier.predict_proba(matrix[[sample]])[0])
        assert pipeline.predict(inputs.iloc[[sample]])[0] == label
        cases.append(dict(case_id=case_id, train_row_index=sample, collision_id=original.collision_id,
                          year=int(original.year), original_features={feature:original[feature] for feature in metadata["original_features"]},
                          encoded_features=dict(zip(mapping.encoded_feature, matrix[sample].tolist())),
                          actual_label=original.severity, predicted_label=label, node_ids=reconstructed_path,
                          leaf_id=node, leaf_raw_counts=dict(zip(classes, raw_counts[node].tolist())),
                          leaf_weighted_counts=dict(zip(classes, weighted_counts[node].tolist())),
                          probabilities=dict(zip(classes, predicted_probability.tolist()))))
    manual_mdi = np.bincount(tree.feature[~is_leaf], weights=decreases[~is_leaf], minlength=15)
    manual_mdi /= manual_mdi.sum()
    np.testing.assert_allclose(manual_mdi, classifier.feature_importances_, rtol=0, atol=CHECK_TOLERANCE)
    assert abs(classifier.feature_importances_.sum()-1) < CHECK_TOLERANCE
    encoded_mdi = mapping.copy()
    encoded_mdi["importance"] = classifier.feature_importances_
    encoded_mdi["split_count"] = np.bincount(tree.feature[~is_leaf], minlength=15)
    encoded_mdi.insert(0, "level", "encoded")
    original_mdi = encoded_mdi.groupby("original_feature", sort=False)[["importance", "split_count"]].sum().reset_index()
    original_mdi.insert(0, "level", "original")
    original_mdi["encoded_feature"] = ""
    mdi_frames = []
    for frame in [encoded_mdi, original_mdi]:
        frame = frame.sort_values("importance", ascending=False, kind="stable").reset_index(drop=True)
        frame.insert(1, "rank", np.arange(1, len(frame)+1))
        mdi_frames.append(frame)
    mdi = pd.concat(mdi_frames, ignore_index=True)
    assert np.isclose(original_mdi.importance.sum(), 1) and original_mdi.split_count.sum() == 582
    tables = {"danhsachnut.csv":nodes, "ungviennutgoc.csv":candidates[0],
              "tonghopungvien.csv":pd.concat(candidate_summaries, ignore_index=True),
              "phantichnutcon.csv":pd.concat([candidates[node] for node in chosen_nodes[1:]], ignore_index=True),
              "phanbonutladepth.csv":pd.DataFrame(depth_rows), "duongdidudoan.csv":pd.DataFrame(path_rows),
              "mdichinhthuc.csv":mdi}
    for path, expected_hash in original_hashes.items():
        assert digest(path) == expected_hash
    assert digest(train_path) == train_hash
    OUTPUT.mkdir()
    for name, frame in tables.items():
        with (OUTPUT/name).open("x", encoding="utf-8-sig", newline="") as stream:
            frame.to_csv(stream, index=False)
    sources = [Path(sklearn.__file__).parent/"tree"/name for name in
               ["_classes.py", "_tree.pyx", "_criterion.pyx", "_utils.pyx", "_splitter.pyx", "_partitioner.pxd", "_partitioner.pyx"]]
    leaf_nodes = nodes.loc[nodes.is_leaf]
    information = dict(
        completed=True, step=10, created_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=perf_counter()-start,
        model_path=model_path.relative_to(ROOT).as_posix(), model_sha256_before=original_hashes[model_path],
        model_sha256_after=digest(model_path), metadata_sha256=original_hashes[metadata_path], train_sha256=train_hash,
        classifier_parameters=parameters, original_features=metadata["original_features"],
        feature_mapping=mapping.to_dict("records"), class_order=classes, report_label_order=LABELS,
        counts_vector_order=classes, class_weights=dict(zip(classes, class_weights.tolist())),
        matrix_format_before_float32=original_matrix_format, reconstruction_dtype="float32",
        formulas=dict(entropy="H(t)=-sum_k p_k*log2(p_k), p_k=w_k*n_k/sum_j(w_j*n_j)",
                      local_information_gain="H(t)-(W_L/W_t)*H(L)-(W_R/W_t)*H(R)",
                      weighted_impurity_decrease="(W_t/W_root)*local_information_gain",
                      threshold="float64(float32(lower))/2 + float64(float32(upper))/2"),
        structure=dict(depth=int(depths.max()), nodes=int(tree.node_count), decision_nodes=int((~is_leaf).sum()),
                       leaves=int(is_leaf.sum()), leaves_by_prediction=leaf_nodes.predicted_label.value_counts().to_dict()),
        root_and_children=nodes.loc[nodes.node_id.isin(chosen_nodes)].to_dict("records"),
        root_calculation=dict(entropy_before=float(entropies[0]),
                              entropy_left=float(entropies[chosen_nodes[1]]), entropy_right=float(entropies[chosen_nodes[2]]),
                              entropy_after=float(entropies[0]-gains[0]), information_gain=float(gains[0]),
                              weighted_impurity_decrease=float(decreases[0])),
        reconstruction=reconstructions, shallow_nodes=nodes.loc[nodes.depth.le(3)].to_dict("records"),
        leaf_analysis=dict(pure_leaves=int((np.count_nonzero(raw_counts[is_leaf], axis=1)==1).sum()),
                           mixed_leaves=int((np.count_nonzero(raw_counts[is_leaf], axis=1)>1).sum()),
                           samples_summary=leaf_nodes.n_samples.describe().to_dict(),
                           weight_summary=leaf_nodes.weighted_n_samples.describe().to_dict(),
                           entropy_summary=leaf_nodes.entropy.describe().to_dict(),
                           satisfied_stop_conditions=stop_statistics,
                           leaves_with_no_verified_condition=int((~leaf_nodes.stop_condition_verified.astype(bool)).sum()),
                           caveat="Các điều kiện thỏa đồng thời được ghi độc lập; không suy ra thứ tự nguyên nhân dừng đã thực thi. Kiểm tra ngưỡng tại lá là phản thực tế khi cây đã dừng do độ sâu/kích thước."),
        representative_selection="First Train row predicted as each label in Slight, Serious, Fatal order; no correctness filter",
        representative_cases=cases, mdi_original=mdi.loc[mdi.level.eq("original")].to_dict("records"),
        mdi_scope="MDI của cây chính thức 5 thuộc tính, không phải MDI cây thăm dò bước 5; không thay đổi Feature Selection",
        checks=dict(all_node_raw_counts_match=True, all_node_weighted_counts_match=True,
                    max_entropy_difference=float(np.max(np.abs(entropies-tree.impurity))),
                    minimum_split_information_gain=float(gains[~is_leaf].min()),
                    all_child_counts_sum_to_parent=True, representative_paths_match=True,
                    representative_leaf_probabilities_match=True, mdi_matches_weighted_impurity_reconstruction=True,
                    encoded_mdi_sum=float(classifier.feature_importances_.sum()), original_mdi_sum=float(original_mdi.importance.sum())),
        reconstruction_limits=["Số ngưỡng tái dựng không phải số lần đánh giá nội bộ đã được log.",
                               "Thứ tự bảng dùng thứ tự đặc trưng mã hóa và ngưỡng tăng dần, không mô phỏng trạng thái RNG hoặc thứ tự thăm đặc trưng nội bộ.",
                               "Mã nguồn splitter dùng hoán vị ngẫu nhiên đặc trưng và chỉ cập nhật khi proxy improvement lớn hơn; chưa tái dựng proxy theo thứ tự cộng dồn Cython.",
                               "Các gain gần nhau trong sai số 1e-12 không chứng minh phép so sánh proxy nội bộ bằng nhau tuyệt đối.",
                               "Dữ liệu sau preprocessing không còn NaN; không tái dựng các nhánh tìm kiếm riêng cho missing values.",
                               "Phép chia tối ưu cục bộ tại nút không chứng minh cây tối ưu toàn cục hoặc quan hệ nhân quả."],
        numerical_tolerance=CHECK_TOLERANCE, feature_comparison_tolerance=float(FEATURE_TOLERANCE),
        sklearn_source_files={path.relative_to(ROOT).as_posix():digest(path) for path in sources},
        versions=dict(python=sys.version, sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__, joblib=joblib.__version__),
        script_sha256=digest(Path(__file__)), output_hashes={name:digest(OUTPUT/name) for name in tables},
        chart_plan=["Cây thực tế độ sâu 0–3: danhsachnut.csv lọc depth<=3, giữ chỉ số nhánh đến phần cây chưa hiển thị",
                    "Nút gốc và hai nút con: raw/weighted counts, entropy, IG",
                    "Information Gain của ứng viên nút gốc và hai nút con: xếp hạng ngưỡng hợp lệ",
                    "Ba đường đi Train: duongdidudoan.csv và representative_cases",
                    "Số nút và lá theo độ sâu: phanbonutladepth.csv",
                    "Phân bố 583 lá theo nhãn và entropy: danhsachnut.csv lọc is_leaf",
                    "MDI của 15 đặc trưng mã hóa và 5 thuộc tính gốc: mdichinhthuc.csv lọc level"],
        scope=dict(train_only=True, model_refitted=False, preprocessing_refitted=False, test_read=False,
                   baseline=False, configuration_changed=False, threshold_changed=False,
                   feature_selection_changed=False, permutation_importance_computed=False,
                   figures_exported=False, notebook_modified=False, next_step_started=False),
    )
    # DataFrame uses NaN for fields that do not apply to leaves or decision nodes.
    for key in ["root_and_children", "shallow_nodes"]:
        information[key] = json.loads(nodes.loc[nodes.node_id.isin(chosen_nodes) if key == "root_and_children" else nodes.depth.le(3)].to_json(orient="records", double_precision=15))
    with (OUTPUT/"thongtincay.json").open("x", encoding="utf-8") as stream:
        json.dump(information, stream, ensure_ascii=False, indent=2, allow_nan=False, default=json_scalar)
        stream.write("\n")
    print("COMPLETE", json.dumps({key:information[key] for key in ["structure", "root_calculation", "leaf_analysis", "checks"]}, default=json_scalar), flush=True)


if __name__ == "__main__":
    main()
