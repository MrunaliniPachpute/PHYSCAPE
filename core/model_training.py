import os
from pathlib import Path
import tempfile

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline


FEATURES = [
    "amplitude_mean",
    "amplitude_variance",
    "amplitude_std",
    "spectral_entropy",
    "fluctuation",
]
FEATURE_SCHEMA_VERSION = "amplitude_features_v1"
MODEL_FORMAT_VERSION = 2
SUPPORTED_SOURCES = {
    "Dataset Replay",
    "Synthetic Demo",
    "Synthetic Demonstration Dataset",
}


def train_model(frame, model_path, training_source=None):
    if frame is None or "occupancy_class_if_available" not in frame:
        return None
    data = frame.dropna(subset=["occupancy_class_if_available"]).copy()
    data = data[data["occupancy_class_if_available"].isin(["Empty", "Low", "Medium", "High"])]
    data = data.reset_index(drop=True)
    if len(data) < 20 or data["occupancy_class_if_available"].nunique() < 2:
        return None
    if not set(FEATURES).issubset(data.columns):
        return None

    X = data[FEATURES]
    y = data["occupancy_class_if_available"]
    evaluation_method = "Stratified train/test split"
    group_values = None
    if "record_group" in data and data["record_group"].notna().any():
        group_values = data["record_group"].astype("string")
        if "source_record_id" in data:
            group_values = group_values.fillna(data["source_record_id"].astype("string"))
        group_values = group_values.fillna(pd.Series(data.index.astype(str), index=data.index))
        groups_per_class = data.assign(_group=group_values).groupby(y)["_group"].nunique()
        group_folds = min(5, int(groups_per_class.min()))
        if group_folds >= 2:
            splitter = StratifiedGroupKFold(
                n_splits=group_folds,
                shuffle=True,
                random_state=42,
            )
            train_indices, test_indices = next(splitter.split(X, y, group_values))
            evaluation_method = (
                f"StratifiedGroupKFold ({group_folds} folds; recording groups held out)"
            )
        else:
            raise ValueError(
                "A group-safe evaluation is not possible: at least one class occurs in fewer "
                "than two distinct recording groups."
            )
        train_groups = set(group_values.iloc[train_indices])
        test_groups = set(group_values.iloc[test_indices])
        if train_groups.intersection(test_groups):
            raise RuntimeError("Recording groups leaked between the training and test partitions.")
    else:
        test_size = min(0.25, max(0.2, 5 / len(data)))
        train_indices, test_indices = train_test_split(
            data.index,
            test_size=test_size,
            random_state=42,
            stratify=y,
        )
        train_indices = data.index.get_indexer(train_indices)
        test_indices = data.index.get_indexer(test_indices)
        train_groups = set()
        test_groups = set()

    X_train, X_test = X.iloc[train_indices], X.iloc[test_indices]
    y_train, y_test = y.iloc[train_indices], y.iloc[test_indices]
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=100,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    labels = ["Empty", "Low", "Medium", "High"]
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        predictions,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    if training_source is None:
        provenance = frame.attrs.get("provenance")
        sources = data["data_source"].dropna().astype(str).unique() if "data_source" in data else []
        training_source = provenance or (sources[0] if len(sources) == 1 else "Unknown")
    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    result = {
        "pipeline": pipeline,
        "training_source": str(training_source),
        "provenance_id": frame.attrs.get("provenance_id"),
        "synthetic_data": "Synthetic" in str(training_source),
        "model_format_version": MODEL_FORMAT_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "evaluation_method": evaluation_method,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "macro_f1": float(f1),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=labels).tolist(),
        "classification_report": report,
        "labels": labels,
        "training_samples": len(X_train),
        "test_samples": len(X_test),
        "training_groups": len(train_groups),
        "test_groups": len(test_groups),
        "group_overlap": len(train_groups.intersection(test_groups)),
        "feature_names": list(FEATURES),
        "test_record_ids": (
            data.iloc[test_indices]["source_record_id"].astype(str).tolist()
            if "source_record_id" in data
            else []
        ),
        "test_actual": y_test.astype(str).tolist(),
        "test_predictions": [str(value) for value in predictions],
    }

    destination = Path(model_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent,
        suffix=".joblib",
        prefix=f".{destination.stem}-",
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        joblib.dump(result, temporary_path)
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)
    return result


def model_supports_features(model_result, feature_names=FEATURES):
    return bool(
        isinstance(model_result, dict)
        and model_result.get("model_format_version") == MODEL_FORMAT_VERSION
        and model_result.get("feature_schema_version") == FEATURE_SCHEMA_VERSION
        and set(feature_names).issubset(model_result.get("feature_names", []))
        and "pipeline" in model_result
    )


def load_model(model_path):
    path = Path(model_path)
    if not path.exists():
        return None
    result = joblib.load(path)
    if (
        isinstance(result, dict)
        and result.get("model_format_version") == MODEL_FORMAT_VERSION
        and result.get("training_source") in SUPPORTED_SOURCES
        and model_supports_features(result)
    ):
        return result
    return None
