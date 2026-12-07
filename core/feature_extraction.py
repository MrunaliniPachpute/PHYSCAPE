import numpy as np
from scipy.signal import welch


def spectral_entropy(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return 0.0
    _, power = welch(values, nperseg=min(128, values.size))
    probabilities = power / (power.sum() + 1e-12)
    probabilities = probabilities[probabilities > 0]
    return float(-np.sum(probabilities * np.log2(probabilities)))


def extract_features(amplitude, phase=None, rssi=None):
    amplitude = np.asarray(amplitude, dtype=np.float64)
    amplitude = amplitude[np.isfinite(amplitude)]
    if amplitude.size == 0:
        amplitude = np.array([0.0])
    result = {
        "amplitude_mean": float(np.mean(amplitude)),
        "amplitude_variance": float(np.var(amplitude)),
        "amplitude_std": float(np.std(amplitude)),
        "spectral_entropy": spectral_entropy(amplitude),
        "fluctuation": float(np.mean(np.abs(np.diff(amplitude)))) if amplitude.size > 1 else 0.0,
        "phase_variance": None,
    }
    if phase is not None:
        phase = np.asarray(phase, dtype=np.float64)
        phase = phase[np.isfinite(phase)]
        if phase.size:
            result["phase_variance"] = float(np.var(phase))
    if rssi is not None:
        result["rssi"] = float(rssi)
    return result
