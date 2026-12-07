from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedGroupKFold

FEATURES = ["amplitude_mean", "amplitude_variance", "amplitude_std", "spectral_entropy", "fluctuation"]


def train_model(frame, model_path, training_source=None):
    if frame is None or "occupancy_class_if_available" not in frame:
        return None
    data = frame.dropna(subset=["occupancy_class_if_available"]).copy()
    data = data[data["occupancy_class_if_available"].isin(["Empty", "Low", "Medium", "High"])]
    if len(data) < 20 or data["occupancy_class_if_available"].nunique() < 2:
        return None
    if not set(FEATURES).issubset(data.columns):
        return None
    X = data[FEATURES].fillna(0)
    y = data["occupancy_class_if_available"]
    groups = data.get("record_group")
    groups_per_class = (
        data.groupby(y)["record_group"].nunique()
        if groups is not None and "record_group" in data
        else pd.Series(dtype=int)
    )
    can_group = (
        groups is not None
        and groups.notna().all()
        and groups.nunique() >= 3
        and y.value_counts().min() >= 3
        and not groups_per_class.empty
        and groups_per_class.min() >= 3
    )
    if can_group:
        splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
        train_indices, test_indices = next(splitter.split(X, y, groups))
        X_train, X_test = X.iloc[train_indices], X.iloc[test_indices]
        y_train, y_test = y.iloc[train_indices], y.iloc[test_indices]
        evaluation_method = "StratifiedGroupKFold (held-out environment/Wi-Fi groups)"
    else:
        test_size = min(0.25, max(0.2, 5 / len(data)))
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        evaluation_method = "Stratified train/test split"
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1))
    ])
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, pred, average="macro", zero_division=0)
    labels = sorted(y.unique())
    if training_source is None:
        sources = data["data_source"].dropna().astype(str).unique() if "data_source" in data else []
        training_source = sources[0] if len(sources) == 1 else "Unknown"
    result = {
        "pipeline": pipeline,
        "training_source": str(training_source),
        "model_format_version": 1,
        "evaluation_method": evaluation_method,
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision),
        "recall": float(recall),
        "macro_f1": float(f1),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=labels).tolist(),
        "labels": labels,
        "training_samples": len(X_train),
        "test_samples": len(X_test),
        "feature_names": list(X.columns),
    }
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(result, model_path)
    return result


def load_model(model_path):
    path = Path(model_path)
    if path.exists():
        try:
            result = joblib.load(path)
            if (
                isinstance(result, dict)
                and result.get("model_format_version") == 1
                and result.get("training_source") in {"Dataset Replay", "Synthetic Demo"}
                and "pipeline" in result
            ):
                return result
            return None
        except Exception:
            return None
    return None
