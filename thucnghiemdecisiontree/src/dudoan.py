"""Dự đoán bằng pipeline Top 5/C13 đã lưu, không huấn luyện hoặc đổi ngưỡng.

Chạy từ repository: python -B -m thucnghiemdecisiontree.src.dudoan --help
Trong Python: model = load_model(); model.predict_one(speed_limit=30,
number_of_vehicles=3, hour=2, road_type="Single carriageway",
light="Darkness - lights lit")
"""

import argparse
import csv
import hashlib
import json
from numbers import Real
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn

from thucnghiemdecisiontree.src.tienxuly import feature_mapping

DEFAULT_MODEL = ROOT / "thucnghiemdecisiontree/models/cayquyetdinh.joblib"
FEATURES = ["speed_limit", "number_of_vehicles", "hour", "road_type", "light"]
LABELS = ["Slight", "Serious", "Fatal"]
OUTPUT_COLUMNS = ["severity_predicted"] + ["probability_" + label.lower() for label in LABELS]
PROBABILITY_NOTE = "Xác suất của cây có trọng số lớp, chưa hiệu chỉnh; không phải xác suất nguy cơ thực tế đã được kiểm chứng."


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scalar(value):
    if isinstance(value, np.generic):
        value = value.item()
    return None if pd.isna(value) else value


class DecisionTreePredictor:
    def __init__(self, model_path=DEFAULT_MODEL):
        path = Path(model_path)
        self.model_path = path if path.is_absolute() else ROOT / path
        self.metadata = json.loads(self.model_path.with_suffix(".json").read_text(encoding="utf-8"))
        if digest(self.model_path) != self.metadata["model_sha256"]:
            raise ValueError("SHA256 model không khớp metadata.")
        self.versions = dict(python=sys.version.split()[0], sklearn=sklearn.__version__,
                             numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                             joblib=joblib.__version__)
        recorded = dict(self.metadata["versions"])
        recorded["python"] = recorded["python"].split()[0]
        mismatches = {key: (recorded.get(key), value) for key, value in self.versions.items()
                      if recorded.get(key) != value}
        if mismatches:
            raise ValueError(f"Phiên bản thư viện khác môi trường đã lưu: {mismatches}")
        self.pipeline = joblib.load(self.model_path)
        self.classifier = self.pipeline.named_steps["classifier"]
        self._validate_model()
        self.mapping = feature_mapping(self.pipeline)
        self.categories, self.imputation = {}, {}
        preprocessor = self.pipeline.named_steps["preprocessor"]
        for name, transformer, columns in preprocessor.transformers_:
            if name == "remainder":
                continue
            self.imputation.update(dict(zip(columns, transformer.named_steps["imputer"].statistics_)))
            if "onehot" in transformer.named_steps:
                self.categories.update(dict(zip(columns, transformer.named_steps["onehot"].categories_)))

    def _validate_model(self):
        metadata, classifier = self.metadata, self.classifier
        required = dict(criterion="entropy", max_depth=10, min_samples_split=50,
                        min_samples_leaf=20, class_weight={"Slight":1,"Serious":3,"Fatal":15},
                        ccp_alpha=0, random_state=42, splitter="best", max_features=None)
        if metadata["candidate_id"] != "C13" or metadata["variant_id"] != "thuoc5":
            raise ValueError("Chỉ hỗ trợ mô hình chính thức Top 5/C13.")
        if classifier.get_params() != metadata["classifier_parameters"] or any(
                classifier.get_params()[key] != value for key, value in required.items()):
            raise ValueError("Cấu hình classifier không khớp mô hình chính thức.")
        if list(self.pipeline.named_steps) != ["prepare", "preprocessor", "classifier"]:
            raise ValueError("Các bước pipeline không khớp metadata.")
        selected = list(self.pipeline.named_steps["prepare"].func.keywords["features"])
        preprocessor = self.pipeline.named_steps["preprocessor"]
        if selected != FEATURES or metadata["original_features"] != FEATURES or preprocessor.feature_names_in_.tolist() != FEATURES:
            raise ValueError("Năm thuộc tính gốc hoặc thứ tự đầu vào không khớp.")
        mapping = feature_mapping(self.pipeline)
        if len(mapping) != 15 or mapping.to_dict("records") != metadata["feature_mapping"] or mapping.encoded_feature.tolist() != metadata["encoded_features"]:
            raise ValueError("Thứ tự hoặc ánh xạ 15 đặc trưng không khớp metadata.")
        if classifier.classes_.tolist() != metadata["classifier_class_order"] or classifier.classes_.tolist() != ["Fatal", "Serious", "Slight"] or metadata["label_order"] != LABELS:
            raise ValueError("Thứ tự lớp không khớp metadata.")
        if metadata["prediction_rule"]["method"] != "Pipeline.predict" or metadata["prediction_rule"]["threshold_tuning"]:
            raise ValueError("Chỉ sử dụng quy tắc predict mặc định, không điều chỉnh ngưỡng.")
        for block in metadata["preprocessing"]["blocks"]:
            transformer = preprocessor.named_transformers_[block["name"]]
            columns = next(columns for name, _, columns in preprocessor.transformers_ if name == block["name"])
            if list(columns) != block["columns"]:
                raise ValueError("Thứ tự cột preprocessing không khớp.")
            for step in block["steps"]:
                fitted = transformer.named_steps[step["name"]]
                for key in ["strategy", "handle_unknown", "drop", "sparse_output"]:
                    if key in step and getattr(fitted, key) != step[key]:
                        raise ValueError(f"Quy tắc preprocessing không khớp: {key}")
                if "statistics" in step and fitted.statistics_.tolist() != step["statistics"]:
                    raise ValueError("Giá trị imputation không khớp metadata.")
                if "categories" in step and [values.tolist() for values in fitted.categories_] != step["categories"]:
                    raise ValueError("Các mức phân loại đã học không khớp metadata.")
        tree = classifier.tree_
        if (classifier.get_depth(), tree.node_count, classifier.get_n_leaves()) != (
                metadata["tree"]["depth"], metadata["tree"]["node_count"], metadata["tree"]["leaf_count"]):
            raise ValueError("Cấu trúc cây không khớp metadata.")
        for name, expected in metadata["original_experiment_provenance"]["hashes"].items():
            if Path(name).name in {"tienxuly.py", "preprocessing.py"} and digest(ROOT/name) != expected:
                raise ValueError(f"Mã preprocessing đã thay đổi: {name}")

    def validate_input(self, data):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Dự đoán nhiều mẫu yêu cầu pandas.DataFrame.")
        if data.empty or not data.columns.is_unique:
            raise ValueError("Dữ liệu phải có ít nhất một hàng và tên cột không trùng.")
        missing = [name for name in FEATURES if name not in data.columns]
        if missing:
            raise ValueError(f"Thiếu thuộc tính bắt buộc: {missing}")
        messages = []
        for feature in FEATURES:
            values = data[feature]
            for position, value in enumerate(values):
                if not pd.api.types.is_scalar(value):
                    raise ValueError(f"Hàng {position}, {feature}: cần một giá trị đơn.")
            present = values.notna()
            if feature in {"hour", "number_of_vehicles", "speed_limit"}:
                if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (str, Real)) for value in values[present]):
                    raise ValueError(f"{feature}: cần số nguyên hoặc chuỗi biểu diễn số nguyên, không nhận boolean.")
                try:
                    numbers = pd.to_numeric(values, errors="raise").to_numpy(dtype=float, na_value=np.nan)
                except (ValueError, TypeError) as error:
                    raise ValueError(f"{feature}: kiểu dữ liệu số không hợp lệ.") from error
                observed = numbers[present.to_numpy()]
                if not np.isfinite(observed).all() or np.any(observed % 1 != 0) or np.any(np.abs(observed)>np.finfo(np.float32).max):
                    raise ValueError(f"{feature}: cần số nguyên hữu hạn có thể biểu diễn bằng float32.")
                valid = ((observed >= 0) & (observed <= 23)) if feature == "hour" else (
                    (observed > 0) | (observed == -1) if feature == "speed_limit" else observed > 0)
                if not valid.all():
                    rule = "số nguyên 0–23" if feature == "hour" else "số nguyên dương hoặc -1 (mã thiếu)" if feature == "speed_limit" else "số nguyên dương"
                    raise ValueError(f"{feature}: yêu cầu {rule}.")
                if feature == "speed_limit":
                    for position in np.flatnonzero(numbers == -1):
                        messages.append(dict(row_position=int(position), feature=feature, kind="missing_code",
                                             message=f"speed_limit=-1 được pipeline xử lý thiếu; median Train={self.imputation[feature]:g}."))
            else:
                if any(not isinstance(value, str) or not value.strip() for value in values[present]):
                    raise ValueError(f"{feature}: cần chuỗi phân loại không rỗng hoặc giá trị thiếu.")
                for position, value in enumerate(values):
                    if pd.isna(value):
                        continue
                    if value not in self.categories[feature]:
                        messages.append(dict(row_position=position, feature=feature, kind="unseen_category",
                                             message=f"{feature}={value!r} chưa được học; handle_unknown='ignore' mã hóa cả nhóm thành 0, khác mức 'Unknown' đã học."))
                    elif value == "Unknown":
                        messages.append(dict(row_position=position, feature=feature, kind="learned_unknown",
                                             message=f"{feature}='Unknown' là mức đã học, có cột One-Hot riêng."))
            for position in np.flatnonzero(~present.to_numpy()):
                messages.append(dict(row_position=int(position), feature=feature, kind="missing_value",
                                     message=f"{feature} thiếu: pipeline dùng thống kê Train đã lưu ({self.imputation[feature]!r})."))
        return messages

    def _predict(self, data):
        messages = self.validate_input(data)
        inputs = data[FEATURES]
        predicted, probabilities = self.pipeline.predict(inputs), self.pipeline.predict_proba(inputs)
        if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-12):
            raise ValueError("Xác suất mô hình không hợp lệ.")
        if not np.array_equal(predicted, self.classifier.classes_[probabilities.argmax(axis=1)]):
            raise ValueError("Dự đoán không khớp quy tắc classifier.")
        return predicted, probabilities, messages

    def predict_many(self, data):
        if isinstance(data, pd.DataFrame) and any(name in data.columns for name in OUTPUT_COLUMNS):
            raise ValueError(f"Đầu vào có tên cột dành cho kết quả: {OUTPUT_COLUMNS}; không ghi đè dữ liệu đầu vào.")
        predicted, probabilities, messages = self._predict(data)
        result = data.copy(deep=True)
        result["severity_predicted"] = predicted
        classes = self.classifier.classes_.tolist()
        for label in LABELS:
            result["probability_" + label.lower()] = probabilities[:, classes.index(label)]
        result.attrs.update(input_messages=messages, probability_note=PROBABILITY_NOTE)
        return result

    def predict_one(self, data=None, **features):
        if data is not None and features:
            raise ValueError("Truyền một dictionary hoặc năm thuộc tính qua keyword, không dùng cả hai.")
        values = data if data is not None else features
        if not isinstance(values, dict):
            raise TypeError("Dự đoán một mẫu yêu cầu dictionary hoặc keyword arguments.")
        return self.explain_prediction(pd.DataFrame([values]))

    def explain_prediction(self, data):
        if not isinstance(data, pd.DataFrame) or len(data) != 1:
            raise ValueError("Giải thích đường đi yêu cầu DataFrame có đúng một hàng.")
        predicted, probabilities, messages = self._predict(data)
        transformed = self.pipeline[:-1].transform(data[FEATURES])
        vector = transformed.toarray()[0] if hasattr(transformed, "toarray") else np.asarray(transformed)[0]
        vector = np.asarray(vector, dtype=np.float32)
        path = self.classifier.decision_path(transformed)
        leaf = int(self.classifier.apply(transformed)[0])
        tree, steps, visited, node = self.classifier.tree_, [], [], 0
        while True:
            visited.append(node)
            step = dict(node_id=node, depth=len(steps), entropy=float(tree.impurity[node]),
                        n_samples=int(tree.n_node_samples[node]), weighted_n_samples=float(tree.weighted_n_node_samples[node]))
            if tree.children_left[node] == -1:
                step.update(is_leaf=True, predicted_label=str(predicted[0]))
                steps.append(step)
                break
            index = int(tree.feature[node])
            name, owner = self.mapping.iloc[index][["encoded_feature", "original_feature"]]
            value, threshold = float(vector[index]), float(tree.threshold[node])
            left = value <= threshold
            operator, branch = ("<=", "left") if left else (">", "right")
            condition = f"{owner} {operator} {threshold:g} (giá trị sau tiền xử lý: {value:g})"
            prefix = f"categorical__{owner}_"
            if name.startswith(prefix) and threshold == .5:
                category = name[len(prefix):]
                condition = f"{owner} {'không phải' if left else 'là'} {category!r} sau tiền xử lý (chỉ báo={value:g})."
            next_node = int(tree.children_left[node] if left else tree.children_right[node])
            step.update(is_leaf=False, encoded_feature=name, original_feature=owner,
                        transformed_value=value, threshold=threshold, operator=operator,
                        branch=branch, next_node_id=next_node, condition=condition)
            steps.append(step)
            node = next_node
        if visited != path.indices.tolist() or node != leaf:
            raise ValueError("Đường đi tái dựng không khớp decision_path/apply.")
        classes = self.classifier.classes_.tolist()
        probabilities = probabilities[0]
        tied = [classes[index] for index in np.flatnonzero(probabilities == probabilities.max())]
        weighted = tree.value[leaf, 0] * tree.weighted_n_node_samples[leaf]
        return dict(input={name:scalar(data.iloc[0][name]) for name in FEATURES},
                    predicted_label=str(predicted[0]), probabilities={label:float(probabilities[classes.index(label)]) for label in LABELS},
                    leaf_id=leaf, path_depth=len(visited)-1, path=steps,
                    encoded_features=dict(zip(self.mapping.encoded_feature, vector.astype(float).tolist())),
                    leaf_weighted_counts={label:float(weighted[classes.index(label)]) for label in LABELS},
                    class_order=classes, tied_maximum_classes=tied,
                    tie_explanation="Bằng xác suất lớn nhất: chọn lớp đầu tiên theo classes_." if len(tied)>1 else None,
                    input_messages=messages, probability_note=PROBABILITY_NOTE)

    def predict_csv(self, input_path, output_path=None, nrows=None):
        if nrows is not None and (isinstance(nrows, bool) or not isinstance(nrows, int) or nrows <= 0):
            raise ValueError("nrows phải là số nguyên dương hoặc None.")
        source = Path(input_path)
        target = Path(output_path) if output_path is not None else None
        if target is not None and target.exists():
            raise FileExistsError(f"Không ghi đè file đã tồn tại: {target}")
        with source.open(encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream), [])
        if not header or len(header) != len(set(header)):
            raise ValueError("CSV rỗng hoặc có tên cột trùng.")
        data = pd.read_csv(source, nrows=nrows, dtype={"collision_id":"string"},
                           keep_default_na=False, na_values=[""])
        result = self.predict_many(data)
        if target is not None:
            with target.open("x", encoding="utf-8-sig", newline="") as stream:
                result.to_csv(stream, index=False)
        return result


def load_model(model_path=DEFAULT_MODEL):
    return DecisionTreePredictor(model_path)


def main():
    parser = argparse.ArgumentParser(description="Dự đoán bằng Decision Tree chính thức Top 5/C13.")
    parser.add_argument("--csv", type=Path, help="CSV UTF-8 có năm thuộc tính bắt buộc; được có cột bổ sung.")
    parser.add_argument("--xuat", type=Path, help="Lưu kết quả CSV vào file mới; không ghi đè.")
    parser.add_argument("--dongdau", type=int, help="Chỉ đọc n dòng đầu của CSV.")
    parser.add_argument("--duongdi", action="store_true", help="Hiện đường đi của mẫu đơn hoặc hàng đầu tiên trong CSV.")
    for name, aliases in [("speed_limit",["--tocdo","--speed-limit"]),
                          ("number_of_vehicles",["--sophuongtien","--number-of-vehicles"]),
                          ("hour",["--gio","--hour"]),("road_type",["--loaiduong","--road-type"]),
                          ("light",["--anhsang","--light"])]:
        parser.add_argument(*aliases, dest=name)
    args = parser.parse_args()
    try:
        model = load_model()
        supplied = {name:getattr(args, name) for name in FEATURES if getattr(args, name) is not None}
        if args.csv is not None:
            if supplied:
                raise ValueError("Chọn CSV hoặc truyền trực tiếp năm thuộc tính.")
            result = model.predict_csv(args.csv, args.xuat, args.dongdau)
            print(result.head(10).to_string(index=False))
            print(f"\nĐã dự đoán {len(result)} hàng; hiển thị tối đa 10 hàng. Thứ tự hàng được giữ nguyên.")
            print(PROBABILITY_NOTE)
            if result.attrs["input_messages"]:
                print(f"Thông báo đầu vào: {len(result.attrs['input_messages'])}; hiển thị tối đa 20 thông báo.")
                print(json.dumps(result.attrs["input_messages"][:20], ensure_ascii=False, indent=2))
            if args.duongdi:
                print("\nĐường đi của hàng đầu tiên:")
                explanation = model.explain_prediction(result.iloc[[0]][FEATURES])
                print(json.dumps(explanation, ensure_ascii=False, indent=2, allow_nan=False))
        else:
            if args.xuat is not None or args.dongdau is not None:
                raise ValueError("--xuat và --dongdau chỉ dùng cùng --csv.")
            if not supplied:
                print("Nhập năm thuộc tính. Để trống một giá trị để pipeline xử lý thiếu bằng thống kê Train đã lưu.")
                supplied = {name:(input(f"{name}: ") or None) for name in FEATURES}
            explanation = model.predict_one(supplied)
            if not args.duongdi:
                explanation = {key:value for key,value in explanation.items() if key not in ["path","encoded_features","leaf_weighted_counts"]}
            print(json.dumps(explanation, ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, TypeError, OSError, EOFError) as error:
        print(f"Lỗi: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())
