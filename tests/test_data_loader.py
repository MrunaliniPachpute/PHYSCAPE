import numpy as np
import pandas as pd
import pytest

from core.data_loader import generate_synthetic, inspect_dataset, load_wimans_records


def test_synthetic_loader_is_labelled_and_nonempty(tmp_path):
    frame = generate_synthetic(limit=40)
    assert len(frame) == 40
    assert set(frame["data_source"]) == {"Synthetic Demo"}
    assert set(frame["occupancy_class_if_available"]) == {"Empty", "Low", "Medium", "High"}


def test_missing_dataset_is_reported():
    result = inspect_dataset("missing-directory")
    assert result["valid"] is False


def test_annotation_only_dataset_is_not_treated_as_loaded_csi(tmp_path):
    pd.DataFrame({
        "label": ["act_1_1"],
        "environment": ["classroom"],
        "wifi_band": ["2.4"],
        "number_of_users": ["1"],
    }).to_csv(tmp_path / "annotation.csv", index=False)

    result = inspect_dataset(tmp_path)

    assert result["annotation_available"] is True
    assert result["record_count"] == 1
    assert result["csi_files"] == 0
    assert result["usable_records"] == 0
    with pytest.raises(ValueError, match="no CSI"):
        load_wimans_records(tmp_path)


def test_loader_matches_real_csi_by_annotation_label(tmp_path):
    amplitude_dir = tmp_path / "wifi_csi" / "amp"
    amplitude_dir.mkdir(parents=True)
    pd.DataFrame({
        "label": ["missing_sample", "act_2_1"],
        "environment": ["classroom", "meeting_room"],
        "wifi_band": ["2.4", "5"],
        "number_of_users": ["0", "4"],
    }).to_csv(tmp_path / "annotation.csv", index=False)
    np.save(amplitude_dir / "act_2_1.npy", np.sin(np.linspace(0, 20, 128)))

    result = load_wimans_records(tmp_path, limit=2)

    assert len(result) == 1
    assert result.iloc[0]["source_record_id"] == "act_2_1"
    assert result.iloc[0]["data_source"] == "Dataset Replay"
    assert result.iloc[0]["occupancy_count_if_available"] == 4
    assert result.iloc[0]["occupancy_class_if_available"] == "High"
