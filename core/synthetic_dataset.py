import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from core.data_loader import SYNTHETIC_MANIFEST_NAME, SYNTHETIC_PROVENANCE, occupancy_class


ACTIVITY_INTENSITY = {
    "nothing": 0.0,
    "sit_down": 0.35,
    "stand_up": 0.35,
    "lie_down": 0.4,
    "pick_up": 0.45,
    "wave": 0.6,
    "rotation": 0.7,
    "walk": 0.85,
    "jump": 1.0,
}


def _file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _signal_for_annotation(row, activity_columns, rng, samples=128):
    count = int(row["number_of_users"])
    activities = [
        str(row[column]).strip().lower()
        for column in activity_columns
        if pd.notna(row[column])
    ]
    movement = (
        float(np.mean([ACTIVITY_INTENSITY.get(activity, 0.45) for activity in activities]))
        if activities
        else 0.0
    )
    time = np.linspace(0.0, 1.0, samples, endpoint=False, dtype=np.float64)
    phase = rng.uniform(0.0, 2.0 * np.pi)
    frequency = rng.uniform(0.7, 4.5)
    baseline = rng.normal(1.0 + 0.004 * count, 0.025)
    motion = (0.008 + 0.025 * movement) * np.sin(2.0 * np.pi * frequency * time + phase)
    secondary = rng.uniform(0.002, 0.014) * np.sin(
        2.0 * np.pi * rng.uniform(2.0, 9.0) * time + rng.uniform(0, 2 * np.pi)
    )
    noise = rng.normal(0.0, 0.012 + 0.0035 * count + rng.uniform(0.0, 0.009), samples)
    drift = np.cumsum(rng.normal(0.0, 0.0015, samples))
    return np.maximum(baseline + motion + secondary + noise + drift, 0.01).astype(np.float32)


def _balanced_sample(frame, count, seed):
    class_order = ["Empty", "Low", "Medium", "High"]
    base, remainder = divmod(count, len(class_order))
    selected = []
    for index, label in enumerate(class_order):
        quota = base + (1 if index < remainder else 0)
        candidates = frame[frame["demo_class"] == label]
        if len(candidates) < quota:
            raise ValueError(
                f"Only {len(candidates)} annotation records are available for {label}; "
                f"{quota} are required."
            )
        selected.append(candidates.sample(n=quota, random_state=seed + index))
    result = pd.concat(selected).sort_values("label", kind="stable").reset_index(drop=True)
    if result["label"].duplicated().any() or len(result) != count:
        raise ValueError("Synthetic record selection did not produce the requested unique count.")
    return result


def generate_synthetic_csi_dataset(dataset_dir, count=90, seed=2026):
    root = Path(dataset_dir).expanduser().resolve()
    annotation_path = root / "annotation.csv"
    if not annotation_path.is_file():
        raise FileNotFoundError(f"Required WiMANS annotation file not found: {annotation_path}")
    if count < 4:
        raise ValueError("At least four records are needed to sample all occupancy classes.")

    frame = pd.read_csv(annotation_path, dtype=str)
    required = {"label", "number_of_users"}
    if not required.issubset(frame.columns):
        raise ValueError(
            "annotation.csv must contain `label` and `number_of_users` columns."
        )
    frame = frame.dropna(subset=["label", "number_of_users"]).copy()
    frame["label"] = frame["label"].astype(str).str.strip()
    if not frame["label"].map(lambda value: re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value)).all():
        raise ValueError("Annotation labels must be safe filename identifiers.")
    frame["number_of_users"] = pd.to_numeric(frame["number_of_users"], errors="coerce")
    frame = frame.dropna(subset=["number_of_users"])
    frame["number_of_users"] = frame["number_of_users"].astype(int)
    frame["demo_class"] = frame["number_of_users"].map(occupancy_class)
    frame = frame.dropna(subset=["demo_class"])
    if frame["label"].duplicated().any():
        raise ValueError("Annotation record identifiers are not unique.")

    selected = _balanced_sample(frame, count, seed)
    activity_columns = [column for column in frame.columns if "activity" in column.lower()]
    amplitude_dir = root / "wifi_csi" / "amp"
    amplitude_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = root / SYNTHETIC_MANIFEST_NAME
    managed_paths = set()
    if manifest_path.exists():
        try:
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Existing synthetic manifest cannot be read: {exc}") from exc
        if (
            previous.get("format_version") != 1
            or previous.get("provenance") != SYNTHETIC_PROVENANCE
            or not isinstance(previous.get("records"), list)
        ):
            raise ValueError("Existing synthetic manifest has an unsupported format.")
        managed_paths = {
            (root / record["path"]).resolve()
            for record in previous["records"]
            if isinstance(record, dict) and isinstance(record.get("path"), str)
        }
    unmanaged_files = {
        path.resolve()
        for path in amplitude_dir.glob("*.npy")
        if path.resolve() not in managed_paths
    }
    if unmanaged_files:
        raise FileExistsError(
            "Unmarked CSI files already exist in the amplitude folder; refusing to overwrite "
            "or mix them with generated demonstration files."
        )

    rng = np.random.default_rng(seed)
    manifest_records = []
    for _, row in selected.iterrows():
        record_id = row["label"]
        destination = amplitude_dir / f"{record_id}.npy"
        temporary = destination.with_name(destination.name + ".tmp")
        signal = _signal_for_annotation(row, activity_columns, rng)
        with temporary.open("wb") as output:
            np.save(output, signal, allow_pickle=False)
        temporary.replace(destination)
        activity_labels = [
            str(row[column])
            for column in activity_columns
            if pd.notna(row[column])
        ]
        manifest_records.append({
            "record_id": record_id,
            "path": destination.relative_to(root).as_posix(),
            "sha256": _file_sha256(destination),
            "annotation_class": row["demo_class"],
            "activity_labels": activity_labels,
            "record_group": record_id.rsplit("_", 1)[0],
            "array_shape": list(signal.shape),
            "dtype": str(signal.dtype),
        })

    current_paths = {
        (root / record["path"]).resolve()
        for record in manifest_records
    }
    for obsolete_path in managed_paths - current_paths:
        if obsolete_path.parent == amplitude_dir.resolve() and obsolete_path.suffix.lower() == ".npy":
            obsolete_path.unlink(missing_ok=True)

    manifest_identity = hashlib.sha256(
        "".join(record["sha256"] for record in manifest_records).encode("ascii")
    ).hexdigest()[:16]
    manifest = {
        "format_version": 1,
        "manifest_id": manifest_identity,
        "provenance": SYNTHETIC_PROVENANCE,
        "notice": "Generated amplitude demonstration signals; not original WiMANS measurements.",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "annotation_file": "annotation.csv",
        "seed": seed,
        "record_count": len(manifest_records),
        "records": manifest_records,
    }
    temporary_manifest = manifest_path.with_name(manifest_path.name + ".tmp")
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    temporary_manifest.replace(manifest_path)
    return manifest


def main():
    parser = argparse.ArgumentParser(
        description="Generate explicitly synthetic CSI amplitude files for PHYSCAPE."
    )
    parser.add_argument("--dataset-dir", default="data/raw/dataset")
    parser.add_argument("--count", type=int, default=90)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    manifest = generate_synthetic_csi_dataset(args.dataset_dir, args.count, args.seed)
    print(
        f"Created {manifest['record_count']} synthetic CSI files "
        f"under {Path(args.dataset_dir) / 'wifi_csi' / 'amp'}."
    )
    print(f"Provenance: {manifest['provenance']} (NOT real Wi-Fi measurements).")
    print(f"Manifest: {Path(args.dataset_dir) / SYNTHETIC_MANIFEST_NAME}")


if __name__ == "__main__":
    main()
