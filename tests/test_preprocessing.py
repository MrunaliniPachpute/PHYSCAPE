import numpy as np
from core.preprocessing import hampel, low_pass


def test_preprocessing_handles_valid_and_outlier_values():
    values = np.ones(128)
    values[64] = 100
    cleaned = hampel(values)
    assert np.isfinite(cleaned).all()
    assert np.max(cleaned) < 100
    assert np.isfinite(low_pass(values)).all()
