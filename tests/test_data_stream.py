import numpy as np
import pandas as pd

from core.data_stream import DatasetReplay


def test_replay_obeys_start_pause_resume_stop():
    replay = DatasetReplay(pd.DataFrame([
        {"timestamp": None, "source_record_id": "sample-a"},
        {"timestamp": None, "source_record_id": "sample-b"},
    ]))

    assert replay.next() is None
    replay.start()
    first = replay.next()
    assert first["source_record_id"] == "sample-a"
    assert first["timestamp_type"] == "Replay receipt time"
    assert replay.processed_count == 1

    replay.pause()
    assert replay.next() is None

    replay.start()
    assert replay.next()["source_record_id"] == "sample-b"
    assert replay.next() is None
    assert replay.processed_count == 2
    replay.stop()
    assert replay.next() is None
    assert replay.processed_count == 0


def test_replay_preprocesses_raw_csi_record_before_counting_it(tmp_path):
    csi_path = tmp_path / "sample.npy"
    np.save(csi_path, np.sin(np.linspace(0, 8, 128)).astype(np.float32))
    replay = DatasetReplay(pd.DataFrame([{
        "timestamp": None,
        "source_record_id": "sample-a",
        "csi_path": str(csi_path),
    }]))
    replay.start()

    record = replay.next()

    assert record["source_record_id"] == "sample-a"
    assert record["amplitude_mean"] is not None
    assert record["spectral_entropy"] is not None
    assert "csi_path" not in record
    assert replay.processed_count == 1
    assert replay.next() is None
    assert replay.processed_count == 1
