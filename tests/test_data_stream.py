import pandas as pd

from core.data_stream import DatasetReplay


def test_replay_obeys_start_pause_resume_stop():
    replay = DatasetReplay(pd.DataFrame([{"timestamp": None, "source_record_id": "sample-a"}]))

    assert replay.next() is None
    replay.start()
    first = replay.next()
    assert first["source_record_id"] == "sample-a"
    assert first["timestamp_type"] == "Replay receipt time"

    replay.pause()
    assert replay.next() is None

    replay.start()
    assert replay.next()["source_record_id"] == "sample-a"
    replay.stop()
    assert replay.next() is None
