import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from core.data_loader import (
    SYNTHETIC_PROVENANCE,
    inspect_dataset,
    load_replay_index,
    load_synthetic_records,
    load_wimans_records,
)
from core.data_stream import DatasetReplay
from core.synthetic_dataset import generate_synthetic_csi_dataset


def _write_annotation(root, rows=12):
    root.mkdir(parents=True, exist_ok=True)
    records = []
    for index in range(rows):
        count = [0, 1, 2, 4][index % 4]
        records.append({
            "label": f"act_{index // 2 + 1}_{index + 1}",
            "environment": "classroom",
            "wifi_band": "2.4",
            "number_of_users": count,
            "user_1_activity": ["nothing", "walk", "wave", "jump"][index % 4],
        })
    path = root / "annotation.csv"
    pd.DataFrame(records).to_csv(path, index=False)
    return path


def test_generator_creates_manifested_amplitude_files_without_changing_annotations(tmp_path):
    annotation = _write_annotation(tmp_path)
    original_digest = hashlib.sha256(annotation.read_bytes()).hexdigest()

    manifest = generate_synthetic_csi_dataset(tmp_path, count=8, seed=7)
    files = sorted((tmp_path / "wifi_csi" / "amp").glob("*.npy"))
    loaded = np.load(files[0], allow_pickle=False)
    inspection = inspect_dataset(tmp_path)
    frame = load_synthetic_records(tmp_path, limit=8)

    assert len(files) == 8
    assert len({file.stem for file in files}) == 8
    assert loaded.shape == (128,)
    assert loaded.dtype == np.float32
    assert manifest["provenance"] == SYNTHETIC_PROVENANCE
    assert inspection["csi_files"] == 8
    assert inspection["matched_records"] == 8
    assert inspection["synthetic_matched_records"] == 8
    assert inspection["real_matched_records"] == 0
    assert frame["data_source"].unique().tolist() == [SYNTHETIC_PROVENANCE]
    assert frame["amplitude_mean"].notna().all()
    replay = DatasetReplay(load_replay_index(tmp_path, "synthetic", limit=8))
    replay.start()
    replayed = replay.next()
    assert replayed["source_record_id"] in set(frame["source_record_id"])
    assert replayed["amplitude_mean"] is not None
    assert "csi_path" not in replayed
    assert hashlib.sha256(annotation.read_bytes()).hexdigest() == original_digest
    with pytest.raises(ValueError, match="No genuine CSI records"):
        load_wimans_records(tmp_path)


def test_tampered_synthetic_file_is_not_reclassified_as_real(tmp_path):
    _write_annotation(tmp_path)
    generate_synthetic_csi_dataset(tmp_path, count=8, seed=7)
    changed = next((tmp_path / "wifi_csi" / "amp").glob("*.npy"))
    np.save(changed, np.zeros(128, dtype=np.float32), allow_pickle=False)

    inspection = inspect_dataset(tmp_path)

    assert inspection["provenance_mismatch_files"] == 1
    assert inspection["real_matched_records"] == 0
    assert inspection["synthetic_matched_records"] == 7
    with pytest.raises(ValueError, match="no longer match"):
        load_wimans_records(tmp_path)


def test_manifest_lists_exact_written_files(tmp_path):
    _write_annotation(tmp_path)
    manifest = generate_synthetic_csi_dataset(tmp_path, count=8, seed=7)
    parsed = json.loads((tmp_path / "synthetic_csi_manifest.json").read_text(encoding="utf-8"))

    assert parsed["record_count"] == 8
    assert len(parsed["records"]) == 8
    assert {record["path"].split("/")[-1] for record in parsed["records"]} == {
        f"{record['record_id']}.npy" for record in manifest["records"]
    }
