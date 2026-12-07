from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from core.feature_extraction import extract_features
from core.preprocessing import low_pass


EXPECTED_DATASET_STRUCTURE = (
    "data/raw/dataset/annotation.csv and either "
    "data/raw/dataset/wifi_csi/amp/*.npy or data/raw/dataset/wifi_csi/mat/*.mat"
)


def _find_column(frame, candidates):
    columns = {str(column).strip().lower(): column for column in frame.columns}
    for candidate in candidates:
        found = columns.get(candidate.lower())
        if found is not None:
            return found
    for candidate in candidates:
        for normalized, original in columns.items():
            if candidate.lower() in normalized:
                return original
    return None


def _find_annotation(root):
    if root.is_file() and root.name.lower() == "annotation.csv":
        return root
    if not root.is_dir():
        return None
    matches = sorted(
        (path for path in root.rglob("*") if path.is_file() and path.name.lower() == "annotation.csv"),
        key=lambda path: (len(path.parts), str(path).lower()),
    )
    return matches[0] if matches else None


def _index_csi_files(root):
    if not root.is_dir():
        return {}
    paths = [
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".npy", ".mat"}
    ]
    paths.sort(key=lambda path: (path.suffix.lower() != ".npy", str(path).lower()))
    return {path.stem.lower(): path for path in reversed(paths)}


def _resolve_count(value):
    if pd.isna(value):
        return None
    try:
        count = int(float(value))
    except (TypeError, ValueError, OverflowError):
        return None
    return count if 0 <= count <= 5 else None


def occupancy_class(count):
    count = _resolve_count(count)
    if count is None:
        return None
    if count == 0:
        return "Empty"
    if count == 1:
        return "Low"
    if count <= 3:
        return "Medium"
    return "High"


def inspect_dataset(dataset_dir):
    root = Path(dataset_dir).expanduser()
    result = {
        "valid": False,
        "annotation_available": False,
        "annotation": None,
        "record_count": 0,
        "csi_files": 0,
        "matched_records": 0,
        "usable_records": 0,
        "columns": [],
        "environments": [],
        "wifi_bands": [],
        "count_distribution": {},
        "error": None,
        "expected_structure": EXPECTED_DATASET_STRUCTURE,
    }
    if not root.exists():
        result["error"] = f"Dataset directory does not exist: {root}"
        return result

    annotation = _find_annotation(root)
    if annotation is None:
        result["error"] = (
            f"No annotation.csv found under {root}. Expected structure: "
            f"{EXPECTED_DATASET_STRUCTURE}"
        )
        return result

    result["annotation"] = annotation
    try:
        frame = pd.read_csv(annotation, dtype=str)
    except (OSError, UnicodeError, pd.errors.ParserError) as exc:
        result["error"] = f"Could not read annotation file {annotation}: {exc}"
        return result

    result["annotation_available"] = True
    result["record_count"] = len(frame)
    result["columns"] = list(frame.columns)
    label_column = _find_column(frame, ["label", "record_id", "sample_id"])
    count_column = _find_column(frame, ["number_of_users", "num_users", "user_count", "occupancy_count"])
    environment_column = _find_column(frame, ["environment"])
    band_column = _find_column(frame, ["wifi_band", "band"])
    if environment_column:
        result["environments"] = sorted(frame[environment_column].dropna().astype(str).unique())
    if band_column:
        result["wifi_bands"] = sorted(frame[band_column].dropna().astype(str).unique())
    if count_column:
        result["count_distribution"] = (
            frame[count_column].dropna().value_counts().sort_index().astype(int).to_dict()
        )

    csi_index = _index_csi_files(root)
    result["csi_files"] = len(csi_index)
    if label_column:
        labels = frame[label_column].dropna().astype(str).str.strip()
        result["matched_records"] = int(labels.str.lower().isin(csi_index).sum())
    result["usable_records"] = result["matched_records"]
    result["valid"] = result["usable_records"] > 0
    if not csi_index:
        result["error"] = (
            f"Found {result['record_count']:,} annotations in {annotation}, but no CSI .npy or .mat "
            f"files. Expected structure: {EXPECTED_DATASET_STRUCTURE}"
        )
    elif not label_column:
        result["error"] = (
            f"CSI files were found under {root}, but the annotation CSV has no sample label column "
            "(expected `label`)."
        )
    elif result["matched_records"] == 0:
        result["error"] = (
            f"Found CSI files under {root}, but none match the annotation sample labels."
        )
    return result


def _read_csi_amplitude(path):
    if path.suffix.lower() == ".npy":
        values = np.load(path, mmap_mode="r", allow_pickle=False)
    else:
        contents = loadmat(path)
        candidates = [
            (name, value)
            for name, value in contents.items()
            if not name.startswith("__")
            and isinstance(value, np.ndarray)
            and np.issubdtype(value.dtype, np.number)
            and value.size
        ]
        if not candidates:
            raise ValueError(f"No numeric CSI array found in {path.name}")
        preferred = {"csi", "amp", "amplitude", "data_csi"}
        candidates.sort(
            key=lambda item: (item[0].lower() not in preferred, -item[1].size)
        )
        values = candidates[0][1]

    values = np.asarray(values).squeeze()
    if np.iscomplexobj(values):
        values = np.abs(values)
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError(f"No finite numeric CSI measurements found in {path.name}")
    return low_pass(values)


def load_wimans_records(dataset_dir, limit=500):
    root = Path(dataset_dir).expanduser()
    inspection = inspect_dataset(root)
    if not inspection["annotation_available"]:
        raise FileNotFoundError(inspection["error"])
    if not inspection["csi_files"]:
        raise ValueError(inspection["error"])
    if not inspection["matched_records"]:
        raise ValueError(inspection["error"])

    annotation = Path(inspection["annotation"])
    frame = pd.read_csv(annotation, dtype=str).head(max(1, int(limit))).copy()
    label_column = _find_column(frame, ["label", "record_id", "sample_id"])
    count_column = _find_column(frame, ["number_of_users", "num_users", "user_count", "occupancy_count"])
    environment_column = _find_column(frame, ["environment"])
    band_column = _find_column(frame, ["wifi_band", "band"])
    csi_index = _index_csi_files(root)
    records = []
    skipped_missing = 0
    skipped_invalid = 0

    for _, row in frame.iterrows():
        label = str(row[label_column]).strip() if label_column and pd.notna(row[label_column]) else ""
        path = csi_index.get(label.lower())
        if path is None:
            skipped_missing += 1
            continue
        try:
            amplitude = _read_csi_amplitude(path)
            features = extract_features(amplitude)
        except (OSError, ValueError, TypeError, EOFError, NotImplementedError):
            skipped_invalid += 1
            continue

        count = _resolve_count(row[count_column]) if count_column else None
        environment = str(row[environment_column]) if environment_column and pd.notna(row[environment_column]) else None
        band = str(row[band_column]) if band_column and pd.notna(row[band_column]) else None
        record_group = f"{environment or 'unknown'}|{band or 'unknown'}"
        records.append({
            "timestamp": None,
            "node_id": None,
            "zone_id": None,
            "wifi_band": band,
            "occupancy_count_if_available": count,
            "occupancy_class_if_available": occupancy_class(count),
            "data_source": "Dataset Replay",
            "environment": environment,
            "record_group": record_group,
            "source_record_id": label or None,
            "rssi": None,
            **features,
        })

    if not records:
        raise ValueError(
            f"No usable CSI records loaded from the first {len(frame):,} annotations. "
            f"Missing matching CSI files: {skipped_missing:,}; invalid CSI files: {skipped_invalid:,}."
        )

    result = pd.DataFrame(records)
    result.attrs["annotation_path"] = str(annotation)
    result.attrs["requested_limit"] = int(limit)
    result.attrs["loaded_records"] = len(result)
    result.attrs["skipped_missing_csi"] = skipped_missing
    result.attrs["skipped_invalid_csi"] = skipped_invalid
    return result


def generate_synthetic(limit=240, seed=42):
    rng = np.random.default_rng(seed)
    records = []
    classes = ["Empty", "Low", "Medium", "High"]
    for i in range(limit):
        class_index = i % 4
        motion = [0.02, 0.12, 0.30, 0.58][class_index]
        t = np.linspace(0, 2, 128)
        amplitude = 1 + motion * np.sin(2 * np.pi * (class_index + 1) * t) + rng.normal(0, 0.06, len(t))
        features = extract_features(low_pass(amplitude))
        records.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "timestamp_type": "Synthetic generation time",
            "node_id": f"Demo Node {(i % 4) + 1}",
            "zone_id": None,
            "wifi_band": None,
            "occupancy_count_if_available": [0, 1, 2, 5][class_index],
            "occupancy_class_if_available": classes[class_index],
            "data_source": "Synthetic Demo",
            "environment": "Synthetic demonstration",
            "record_group": None,
            "source_record_id": f"demo-{i + 1}",
            "rssi": None,
            **features,
        })
    return pd.DataFrame(records)
