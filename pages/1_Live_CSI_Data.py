import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from config import DATASET_DIR, DATABASE_PATH, MODEL_DIR
from core.data_loader import generate_synthetic, inspect_dataset, load_wimans_records
from core.data_stream import DatasetReplay
from core.model_training import load_model
from core.prediction import predict_record
from database.db_manager import DatabaseManager


@st.cache_data(ttl=120)
def cached_dataset_inspection(dataset_dir):
    return inspect_dataset(dataset_dir)


@st.cache_resource
def get_database():
    return DatabaseManager(DATABASE_PATH)


def _start_replay(mode, dataset_dir, dataset_limit):
    if mode == "Real Dataset Replay":
        try:
            frame = load_wimans_records(dataset_dir, limit=dataset_limit)
        except (FileNotFoundError, ValueError, OSError) as exc:
            st.session_state.replay = None
            st.session_state.replay_status = "Stopped"
            st.error(f"Real dataset replay did not start: {exc}")
            return
    else:
        frame = generate_synthetic(limit=max(dataset_limit, 240))

    replay = DatasetReplay(frame)
    replay.start()
    st.session_state.replay = replay
    st.session_state.replay_status = "Running"
    st.session_state.replay_source = mode
    st.session_state.replay_dataset_dir = str(dataset_dir)
    model = load_model(MODEL_DIR / "physcape_rf.joblib")
    st.session_state.replay_model = (
        model if model and model["training_source"] == frame.iloc[0]["data_source"] else None
    )
    st.session_state.live_records = pd.DataFrame()
    st.success(f"Started {mode} with {len(frame):,} prepared records.")


st.title("Live CSI Data Monitor")
st.caption("Replay-time stream from real dataset records or an explicitly simulated demonstration stream.")

mode = st.radio(
    "Data source",
    ["Real Dataset Replay", "Synthetic Demo"],
    horizontal=True,
    help="Real replay requires matching WiMANS annotation labels and CSI .npy/.mat files. Synthetic Demo is generated numerical data.",
    key="source_mode",
)

dataset_dir = st.text_input(
    "WiMANS dataset directory",
    value=str(DATASET_DIR),
    help="Default: data/raw/dataset. The loader searches for annotation.csv and matching CSI files below this folder.",
)
inspection = cached_dataset_inspection(dataset_dir)

previous_source = st.session_state.get("active_replay_source")
previous_directory = st.session_state.get("active_replay_directory")
if previous_source is not None and (
    previous_source != mode or previous_directory != dataset_dir
):
    replay = st.session_state.get("replay")
    if replay:
        replay.stop()
    st.session_state.replay = None
    st.session_state.replay_status = "Stopped"
    st.session_state.live_records = pd.DataFrame()
st.session_state.active_replay_source = mode
st.session_state.active_replay_directory = dataset_dir

if "replay_status" not in st.session_state:
    st.session_state.replay_status = "Stopped"
if "replay" not in st.session_state:
    st.session_state.replay = None
if "live_records" not in st.session_state:
    st.session_state.live_records = pd.DataFrame()

if mode == "Real Dataset Replay":
    data_col, signal_col, match_col = st.columns(3)
    data_col.metric("Annotations", f"{inspection['record_count']:,}")
    signal_col.metric("CSI files", f"{inspection['csi_files']:,}")
    match_col.metric("Label-matched records", f"{inspection['matched_records']:,}")
    if inspection["usable_records"]:
        st.success(
            f"Real CSI available: {inspection['usable_records']:,} annotation labels match .npy/.mat CSI files."
        )
    else:
        st.warning(
            "Real CSI records are not loaded. Annotation labels alone are not signal measurements."
        )
        st.info(inspection["error"] or inspection["expected_structure"])
        st.markdown(
            "Expected extracted files:\n"
            "```text\n"
            "data/raw/dataset/annotation.csv\n"
            "data/raw/dataset/wifi_csi/amp/act_1_1.npy\n"
            "# or data/raw/dataset/wifi_csi/mat/act_1_1.mat\n"
            "```"
        )
else:
    st.info("Synthetic Demo values are simulated and are not Wi-Fi sensor or WiMANS measurements.")

start_col, pause_col, stop_col, batch_col, refresh_col = st.columns([1, 1, 1, 1.4, 1.7])
dataset_limit = 500
with start_col:
    start = st.button(
        "Start / Resume",
        help="Start a single replay engine, or resume a paused replay at its current position.",
        use_container_width=True,
    )
with pause_col:
    pause = st.button(
        "Pause",
        help="Pause the current replay without discarding its position.",
        use_container_width=True,
    )
with stop_col:
    stop = st.button(
        "Stop",
        help="Stop and discard the current replay engine.",
        use_container_width=True,
    )
with batch_col:
    records_per_step = st.slider(
        "Records per Step",
        min_value=1,
        max_value=20,
        value=5,
        help="Number of prepared records added to the monitor on each refresh.",
    )
with refresh_col:
    refresh_seconds = st.slider(
        "Replay Refresh Interval (s)",
        min_value=1,
        max_value=10,
        value=2,
        help="Seconds between Streamlit refreshes while replay is running.",
    )

if start:
    current_replay = st.session_state.get("replay")
    can_resume = (
        current_replay is not None
        and st.session_state.get("replay_status") == "Paused"
        and st.session_state.get("replay_source") == mode
        and st.session_state.get("replay_dataset_dir") == dataset_dir
    )
    if can_resume:
        current_replay.start()
        st.session_state.replay_status = "Running"
    else:
        _start_replay(mode, dataset_dir, dataset_limit)

if pause:
    current_replay = st.session_state.get("replay")
    if current_replay is not None and st.session_state.replay_status == "Running":
        current_replay.pause()
        st.session_state.replay_status = "Paused"

if stop:
    current_replay = st.session_state.get("replay")
    if current_replay is not None:
        current_replay.stop()
    st.session_state.replay = None
    st.session_state.replay_model = None
    st.session_state.replay_status = "Stopped"

if st.session_state.replay_status == "Running":
    st_autorefresh(interval=refresh_seconds * 1000, key="physcape_live_replay_refresh")
    replay = st.session_state.replay
    incoming = []
    for _ in range(records_per_step):
        record = replay.next()
        if record is None:
            break
        model = st.session_state.get("replay_model")
        if model:
            predicted_class, confidence = predict_record(model, record)
            record["predicted_class"] = predicted_class
            record["prediction_confidence"] = confidence
        else:
            record["predicted_class"] = None
            record["prediction_confidence"] = None
        incoming.append(record)

    if incoming:
        new_records = pd.DataFrame(incoming)
        st.session_state.live_records = pd.concat(
            [new_records, st.session_state.live_records],
            ignore_index=True,
        ).head(500)
        get_database().insert_readings(new_records)

records = st.session_state.live_records
status = st.session_state.replay_status
status_column, source_column, count_column, model_column = st.columns(4)
status_column.metric("Replay Status", status)
source_column.metric("Selected Source", mode)
count_column.metric("Records Received", len(records))
model_column.metric(
    "Compatible ML Model",
    "Loaded" if st.session_state.get("replay_model") else "Not available",
)

if status == "Running":
    st.caption("Auto-refresh is active. Each refresh processes the configured batch in this session; no worker process is started.")
elif status == "Paused":
    st.caption("Replay is paused. Use Start / Resume to continue from the current record.")
else:
    st.caption("Replay is stopped. Choose a source and use Start / Resume.")

if not records.empty:
    st.subheader("Latest record")
    latest = records.iloc[0]
    latest_class = latest.get("predicted_class") or latest.get("occupancy_class_if_available") or "Unavailable"
    class_origin = (
        "ML prediction"
        if latest.get("predicted_class")
        else "Annotation/demo label"
        if latest.get("occupancy_class_if_available")
        else "Unavailable"
    )
    metric_a, metric_b, metric_c = st.columns(3)
    metric_a.metric("Occupancy Class", latest_class)
    metric_b.metric("Class Origin", class_origin)
    metric_c.metric("Source Record", latest.get("source_record_id") or "Not supplied")
    st.caption(
        f"Replay/receipt time: {latest.get('timestamp') or 'not supplied'} "
        f"({latest.get('timestamp_type', 'dataset timestamp unavailable')})"
    )

    measurements = [
        ("Amplitude mean", "amplitude_mean"),
        ("Amplitude variance", "amplitude_variance"),
        ("Amplitude standard deviation", "amplitude_std"),
        ("Spectral entropy", "spectral_entropy"),
        ("Phase variance", "phase_variance"),
        ("RSSI", "rssi"),
    ]
    visible_measurements = [
        (label, column)
        for label, column in measurements
        if column in records and records[column].notna().any()
    ]
    if visible_measurements:
        chart = go.Figure()
        for label, column in visible_measurements:
            chart.add_trace(
                go.Scatter(
                    y=records[column].head(120).iloc[::-1],
                    mode="lines+markers",
                    name=label,
                )
            )
        chart.update_layout(
            title="Available signal measurements",
            template="plotly_dark",
            height=360,
            paper_bgcolor="#172033",
            plot_bgcolor="#172033",
            margin=dict(l=20, r=20, t=50, b=20),
        )
        st.plotly_chart(chart, use_container_width=True)

    st.subheader("Replay records")
    st.dataframe(records.head(100), use_container_width=True)
    st.download_button(
        "Download current records as CSV",
        records.to_csv(index=False),
        "physcape_records.csv",
        "text/csv",
    )
