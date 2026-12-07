from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import string

import numpy as np
import pandas as pd
from scipy.io import loadmat

from core.feature_extraction import extract_features
from core.preprocessing import low_pass


EXPECTED_DATASET_STRUCTURE = (
    "data/raw/dataset/annotation.csv and either "
    "data/raw/dataset/wifi_csi/amp/*.npy or data/raw/dataset/wifi_csi/mat/*.mat"
)
SYNTHETIC_MANIFEST_NAME = "synthetic_csi_manifest.json"
SYNTHETIC_PROVENANCE = "Synthetic Demonstration Dataset"


def _read_synthetic_manifest(root):
    path = root / SYNTHETIC_MANIFEST_NAME
    if not path.exists():
        return None, None
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return None, f"Could not read synthetic provenance manifest {path}: {exc}"
    if (
        not isinstance(manifest, dict)
        or manifest.get("format_version") != 1
        or manifest.get("provenance") != SYNTHETIC_PROVENANCE
        or not isinstance(manifest.get("records"), list)
        or manifest.get("record_count") != len(manifest.get("records", []))
    ):
        return None, f"Synthetic provenance manifest {path} has an unsupported format."
    record_ids = []
    for entry in manifest["records"]:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("record_id"), str)
            or not isinstance(entry.get("path"), str)
        ):
            return None, f"Synthetic provenance manifest {path} contains an invalid file record."
        entry_path = Path(entry["path"])
        digest = str(entry.get("sha256", ""))
        record_id = entry["record_id"].strip()
        if (
            len(digest) != 64
            or any(character not in string.hexdigits for character in digest)
            or entry_path.is_absolute()
            or ".." in entry_path.parts
            or entry_path.suffix.lower() != ".npy"
            or not record_id
        ):
            return None, f"Synthetic provenance manifest {path} contains an invalid file record."
        record_ids.append(record_id.lower())
    if len(record_ids) != len(set(record_ids)):
        return None, f"Synthetic provenance manifest {path} contains duplicate record identifiers."
    return manifest, None


def _manifest_file_map(root, manifest):
    entries = {}
    if manifest is None:
        return entries
    root = root.resolve()
    for entry in manifest["records"]:
        if not isinstance(entry, dict):
            continue
        record_id = str(entry.get("record_id", "")).strip().lower()
        relative_path = entry.get("path")
        digest = str(entry.get("sha256", "")).lower()
        if not record_id or not isinstance(relative_path, str) or len(digest) != 64:
            continue
        path = (root / relative_path).resolve()
        if root not in path.parents or path.suffix.lower() != ".npy":
            continue
        entries[record_id] = {"path": path, "sha256": digest}
    return entries


def _sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _record_group(record_id):
    parts = str(record_id).strip().rsplit("_", 1)
    return parts[0] if len(parts) == 2 and parts[0] and parts[1] else str(record_id)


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
        "real_matched_records": 0,
        "synthetic_csi_files": 0,
        "synthetic_matched_records": 0,
        "provenance_mismatch_files": 0,
        "provenance": "No CSI files",
        "synthetic_manifest": None,
        "synthetic_manifest_error": None,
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
    manifest, manifest_error = _read_synthetic_manifest(root)
    result["synthetic_manifest_error"] = manifest_error
    if manifest is not None:
        result["synthetic_manifest"] = root / SYNTHETIC_MANIFEST_NAME
    manifest_files = _manifest_file_map(root, manifest)
    verified_synthetic_ids = set()
    for record_id, entry in manifest_files.items():
        actual = csi_index.get(record_id)
        if actual is None or actual.resolve() != entry["path"]:
            continue
        try:
            verified = _sha256_file(actual) == entry["sha256"]
        except OSError:
            verified = False
        if verified:
            verified_synthetic_ids.add(record_id)
        else:
            result["provenance_mismatch_files"] += 1
    result["synthetic_csi_files"] = len(verified_synthetic_ids)
    if label_column:
        labels = frame[label_column].dropna().astype(str).str.strip()
        result["matched_records"] = int(labels.str.lower().isin(csi_index).sum())
        result["synthetic_matched_records"] = int(
            labels.str.lower().isin(verified_synthetic_ids).sum()
        )
        result["real_matched_records"] = int(
            sum(
                label.lower() in csi_index
                and label.lower() not in manifest_files
                for label in labels
            )
        )
    result["usable_records"] = result["matched_records"]
    result["valid"] = result["usable_records"] > 0
    if result["synthetic_csi_files"] and result["real_matched_records"]:
        result["provenance"] = "Mixed CSI sources"
    elif result["synthetic_csi_files"]:
        result["provenance"] = SYNTHETIC_PROVENANCE
    elif result["csi_files"]:
        result["provenance"] = (
            "Invalid synthetic provenance marker"
            if manifest_error or result["provenance_mismatch_files"]
            else "Dataset CSI files (no synthetic marker)"
        )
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


def process_csi_file(path):
    return extract_features(_read_csi_amplitude(Path(path)))


def _matching_annotation_rows(dataset_dir, limit, source):
    root = Path(dataset_dir).expanduser()
    inspection = inspect_dataset(root)
    if not inspection["annotation_available"]:
        raise FileNotFoundError(inspection["error"])
    if inspection["synthetic_manifest_error"]:
        raise ValueError(inspection["synthetic_manifest_error"])
    if not inspection["csi_files"]:
        raise ValueError(inspection["error"])

    manifest, _ = _read_synthetic_manifest(root)
    manifest_files = _manifest_file_map(root, manifest)
    if source == "real":
        if inspection["provenance_mismatch_files"]:
            raise ValueError(
                "CSI files listed in the synthetic manifest no longer match their recorded "
                "checksums. They are excluded from real replay until the provenance issue is resolved."
            )
        if inspection["real_matched_records"] == 0:
            raise ValueError(
                "No genuine CSI records are available for real replay. "
                f"Detected {inspection['synthetic_matched_records']:,} checksum-verified synthetic "
                "demonstration records; select Synthetic Demonstration Dataset explicitly."
            )
        selected_ids = {
            record_id for record_id in _index_csi_files(root)
            if record_id not in manifest_files
        }
    elif source == "synthetic":
        if inspection["synthetic_matched_records"] == 0:
            raise ValueError(
                "No checksum-verified synthetic CSI records were found. Generate them with "
                "`python -m core.synthetic_dataset` and confirm the provenance manifest is present."
            )
        selected_ids = set(manifest_files)
    else:
        raise ValueError(f"Unsupported data provenance: {source}")

    annotation = Path(inspection["annotation"])
    frame = pd.read_csv(annotation, dtype=str)
    label_column = _find_column(frame, ["label", "record_id", "sample_id"])
    count_column = _find_column(frame, ["number_of_users", "num_users", "user_count", "occupancy_count"])
    environment_column = _find_column(frame, ["environment"])
    band_column = _find_column(frame, ["wifi_band", "band"])
    if not label_column:
        raise ValueError("The annotation CSV has no sample identifier column named `label`.")
    csi_index = _index_csi_files(root)
    matched_rows = []
    for _, row in frame.iterrows():
        label = str(row[label_column]).strip() if pd.notna(row[label_column]) else ""
        key = label.lower()
        path = csi_index.get(key)
        if key not in selected_ids or path is None:
            continue
        if source == "synthetic":
            entry = manifest_files.get(key)
            if entry is None or path.resolve() != entry["path"]:
                continue
            try:
                hash_matches = _sha256_file(path) == entry["sha256"]
            except OSError:
                hash_matches = False
            if not hash_matches:
                continue
        matched_rows.append((row, label, path))
        if len(matched_rows) >= max(1, int(limit)):
            break
    if not matched_rows:
        raise ValueError("No valid annotation-to-CSI matches were found for the selected source.")
    return (
        root,
        annotation,
        matched_rows,
        count_column,
        environment_column,
        band_column,
        manifest,
        inspection,
    )


def _make_record(row, label, path, count_column, environment_column, band_column, source):
    count = _resolve_count(row[count_column]) if count_column else None
    environment = str(row[environment_column]) if environment_column and pd.notna(row[environment_column]) else None
    band = str(row[band_column]) if band_column and pd.notna(row[band_column]) else None
    return {
        "timestamp": None,
        "node_id": None,
        "zone_id": None,
        "wifi_band": band,
        "occupancy_count_if_available": count,
        "occupancy_class_if_available": occupancy_class(count),
        "data_source": SYNTHETIC_PROVENANCE if source == "synthetic" else "Dataset Replay",
        "environment": environment,
        "record_group": _record_group(label),
        "source_record_id": label or None,
        "csi_path": str(path),
        "rssi": None,
    }


def _load_records(dataset_dir, limit, source, include_features):
    (
        root,
        annotation,
        matched_rows,
        count_column,
        environment_column,
        band_column,
        manifest,
        inspection,
    ) = _matching_annotation_rows(dataset_dir, limit, source)
    records = []
    skipped_invalid = 0
    for row, label, path in matched_rows:
        record = _make_record(
            row, label, path, count_column, environment_column, band_column, source
        )
        if include_features:
            try:
                record.update(process_csi_file(path))
            except (OSError, ValueError, TypeError, EOFError, NotImplementedError):
                skipped_invalid += 1
                continue
        records.append(record)
    if not records:
        raise ValueError(
            f"No usable CSI records loaded from the selected annotations. "
            f"Invalid CSI files: {skipped_invalid:,}."
        )
    result = pd.DataFrame(records)
    result.attrs["annotation_path"] = str(annotation)
    result.attrs["requested_limit"] = int(limit)
    result.attrs["loaded_records"] = len(result)
    result.attrs["skipped_invalid_csi"] = skipped_invalid
    result.attrs["provenance"] = SYNTHETIC_PROVENANCE if source == "synthetic" else "Dataset Replay"
    result.attrs["provenance_id"] = manifest.get("manifest_id") if manifest else None
    result.attrs["synthetic_manifest"] = str(root / SYNTHETIC_MANIFEST_NAME) if manifest else None
    result.attrs["annotation_matches"] = inspection["matched_records"]
    result.attrs["synthetic_matched_records"] = inspection["synthetic_matched_records"]
    return result


def load_wimans_records(dataset_dir, limit=500):
    return _load_records(dataset_dir, limit, source="real", include_features=True)


def load_synthetic_records(dataset_dir, limit=500):
    return _load_records(dataset_dir, limit, source="synthetic", include_features=True)


def load_replay_index(dataset_dir, source, limit=500):
    if source not in {"real", "synthetic"}:
        raise ValueError(f"Unsupported replay provenance: {source}")
    frame = _load_records(dataset_dir, limit, source=source, include_features=False)
    frame["_prefetched_features"] = None
    frame.at[0, "_prefetched_features"] = process_csi_file(frame.iloc[0]["csi_path"])
    frame.attrs["replay_index"] = True
    return frame


def generate_synthetic(limit=240, seed=42):
    rng = np.random.default_rng(seed)
    records = []
    classes = ["Empty", "Low", "Medium", "High"]
    counts = [0, 1, 2, 5]
    for i in range(limit):
        class_index = i % 4
        count = counts[class_index]
        t = np.linspace(0, 1, 128, endpoint=False)
        amplitude = (
            rng.normal(1.0 + 0.004 * count, 0.025)
            + rng.uniform(0.008, 0.03) * np.sin(
                2 * np.pi * rng.uniform(0.7, 4.5) * t + rng.uniform(0, 2 * np.pi)
            )
            + rng.normal(0, 0.012 + 0.0035 * count + rng.uniform(0, 0.009), len(t))
            + np.cumsum(rng.normal(0, 0.0015, len(t)))
        )
        features = extract_features(low_pass(amplitude))
        records.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "timestamp_type": "Synthetic generation time",
            "node_id": f"Demo Node {(i % 4) + 1}",
            "zone_id": None,
            "wifi_band": None,
            "occupancy_count_if_available": count,
            "occupancy_class_if_available": classes[class_index],
            "data_source": "Synthetic Demo",
            "environment": "Synthetic demonstration",
            "record_group": None,
            "source_record_id": f"demo-{i + 1}",
            "rssi": None,
            **features,
        })
    return pd.DataFrame(records)
