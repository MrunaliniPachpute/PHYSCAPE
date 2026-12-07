import pandas as pd

from core.data_loader import generate_synthetic
from core.data_stream import DatasetReplay
from core.model_training import train_model
from core.replay_runtime import process_replay_tick


def test_replay_ticks_process_once_pause_and_resume_predictions(tmp_path):
    training = generate_synthetic(limit=80, seed=9)
    model = train_model(training, tmp_path / "model.joblib", "Synthetic Demo")
    replay = DatasetReplay(generate_synthetic(limit=3, seed=11))
    replay.start()
    state = {
        "replay": replay,
        "replay_status": "Running",
        "replay_model": model,
        "live_records": pd.DataFrame(),
        "records_received": 0,
        "last_replay_tick": None,
    }

    assert process_replay_tick(state, 0, 1) == 1
    assert process_replay_tick(state, 0, 1) == 0
    assert state["records_received"] == 1
    assert state["live_records"].iloc[0]["predicted_class"] in {"Empty", "Low", "Medium", "High"}
    assert state["live_records"].iloc[0]["prediction_confidence"] is not None

    replay.pause()
    state["replay_status"] = "Paused"
    assert process_replay_tick(state, 1, 1) == 0
    assert state["records_received"] == 1

    replay.start()
    state["replay_status"] = "Running"
    assert process_replay_tick(state, 1, 1) == 1
    assert process_replay_tick(state, 2, 1) == 1
    assert state["records_received"] == 3
    assert state["replay_status"] == "Completed"
    assert state["live_records"]["replay_sequence"].tolist() == [3, 2, 1]
