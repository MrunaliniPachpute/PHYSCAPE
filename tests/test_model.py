import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from core.data_loader import generate_synthetic
from core.model_training import train_model


def test_model_training_creates_real_evaluation(tmp_path):
    frame = generate_synthetic(limit=100)
    result = train_model(frame, tmp_path / "model.joblib")
    assert result is not None
    assert 0 <= result["accuracy"] <= 1
    assert result["accuracy"] < 1
    assert result["test_samples"] > 0
    assert result["training_source"] == "Synthetic Demo"
    assert result["evaluation_method"] == "Stratified train/test split"
    assert result["accuracy"] == accuracy_score(result["test_actual"], result["test_predictions"])
    assert result["test_samples"] == len(result["test_actual"])
    assert sum(map(sum, result["confusion_matrix"])) == result["test_samples"]
    assert result["feature_schema_version"] == "amplitude_features_v1"
    assert (tmp_path / "model.joblib").exists()


def test_training_holds_recording_groups_out_and_reports_only_test_predictions(tmp_path):
    rng = np.random.default_rng(42)
    rows = []
    classes = ["Empty", "Low", "Medium", "High"]
    for class_index, label in enumerate(classes):
        for group_index in range(5):
            for record_index in range(5):
                rows.append({
                    "occupancy_class_if_available": label,
                    "record_group": f"session-{class_index}-{group_index}",
                    "source_record_id": f"{class_index}-{group_index}-{record_index}",
                    "amplitude_mean": float(1 + rng.normal(0, 0.02)),
                    "amplitude_variance": float(rng.uniform(0.001, 0.02)),
                    "amplitude_std": float(rng.uniform(0.01, 0.15)),
                    "spectral_entropy": float(rng.uniform(1, 5)),
                    "fluctuation": float(rng.uniform(0.001, 0.1)),
                    "data_source": "Synthetic Demonstration Dataset",
                })
    result = train_model(pd.DataFrame(rows), tmp_path / "group-model.joblib")

    assert result["evaluation_method"].startswith("StratifiedGroupKFold")
    assert result["group_overlap"] == 0
    assert result["training_groups"] + result["test_groups"] == 20
    assert result["test_samples"] == len(result["test_actual"])
    assert result["accuracy"] == accuracy_score(result["test_actual"], result["test_predictions"])
    assert set(result["classification_report"]) >= {
        "Empty", "Low", "Medium", "High", "macro avg"
    }
