import numpy as np
from core.feature_extraction import extract_features


def test_feature_extraction_returns_expected_keys():
    features = extract_features(np.sin(np.linspace(0, 6, 128)), np.cos(np.linspace(0, 6, 128)), -55)
    assert "amplitude_mean" in features
    assert "amplitude_variance" in features
    assert "spectral_entropy" in features
    assert features["phase_variance"] is not None
