from core.data_loader import generate_synthetic
from core.model_training import train_model


def test_model_training_creates_real_evaluation(tmp_path):
    frame = generate_synthetic(limit=100)
    result = train_model(frame, tmp_path / "model.joblib")
    assert result is not None
    assert 0 <= result["accuracy"] <= 1
    assert result["test_samples"] > 0
    assert result["training_source"] == "Synthetic Demo"
    assert result["evaluation_method"] == "Stratified train/test split"
    assert (tmp_path / "model.joblib").exists()
