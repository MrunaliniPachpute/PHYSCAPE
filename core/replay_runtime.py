import pandas as pd

from core.prediction import predict_record


def process_replay_tick(state, refresh_count, records_per_step, database=None):
    replay = state.get("replay")
    if state.get("replay_status") != "Running" or replay is None:
        return 0
    if state.get("last_replay_tick") == refresh_count:
        return 0
    state["last_replay_tick"] = refresh_count

    incoming = []
    for _ in range(max(1, int(records_per_step))):
        record = replay.next()
        if record is None:
            break
        model = state.get("replay_model")
        prediction, confidence = predict_record(model, record)
        record["predicted_class"] = prediction
        record["prediction_confidence"] = confidence
        record["replay_sequence"] = state.get("records_received", 0) + len(incoming) + 1
        incoming.append(record)

    if incoming:
        new_records = pd.DataFrame(incoming)
        existing = state.get("live_records", pd.DataFrame())
        state["live_records"] = pd.concat(
            [new_records, existing],
            ignore_index=True,
        ).head(500)
        state["records_received"] = state.get("records_received", 0) + len(incoming)
        if database is not None:
            database.insert_readings(new_records)

    if replay.index >= len(replay.frame):
        state["replay_status"] = "Completed"
    return len(incoming)
