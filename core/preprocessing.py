import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfiltfilt


def finite_array(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return arr


def hampel(values, window=5, threshold=3.0):
    arr = finite_array(values)
    if arr.size < 3:
        return arr
    median = median_filter(arr, size=window, mode="nearest")
    deviation = np.abs(arr - median)
    mad = median_filter(deviation, size=window, mode="nearest")
    mask = deviation > threshold * 1.4826 * np.maximum(mad, 1e-9)
    cleaned = arr.copy()
    cleaned[mask] = median[mask]
    return cleaned


def low_pass(values, cutoff=0.15, order=3):
    arr = hampel(values)
    if arr.size < 9:
        return arr
    cutoff = min(max(float(cutoff), 0.01), 0.49)
    sos = butter(order, cutoff, btype="low", output="sos")
    try:
        return sosfiltfilt(sos, arr)
    except ValueError:
        return arr
