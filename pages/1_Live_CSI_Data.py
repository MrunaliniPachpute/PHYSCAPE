from pathlib import Path
import sqlite3

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from config import DATASET_DIR, DATABASE_PATH, MODEL_DIR
from core.data_loader import (
    SYNTHETIC_PROVENANCE,
    inspect_dataset,
    load_replay_index,
)
from core.data_stream import DatasetReplay
from core.model_training import load_model, model_supports_features
from core.replay_runtime import process_replay_tick
from database.db_manager import DatabaseManager


@st.cache_data(ttl=30)
def cached_dataset_inspection(dataset_dir, _manifest_mtime, _annotation_mtime):
    return inspect_dataset(dataset_dir)


@st.cache_resource
def get_database():
    return DatabaseManager(DATABASE_PATH)


def _file_mtime(path):
    try:
        return Path(path).stat().st_mtime_ns
    except OSError:
        return None


def _persist_source_selection():
    st.session_state.selected_replay_source = st.session_state.source_mode_widget


def _persist_dataset_directory():
    st.session_state.selected_dataset_directory = st.session_state.dataset_directory_widget


def _persist_step_size():
    st.session_state.replay_step_size = st.session_state.step_size_widget


def _persist_refresh_interval():
    st.session_state.replay_interval_seconds = st.session_state.refresh_interval_widget


for key, default in {
    "replay_status": "Stopped",
    "replay": None,
    "live_records": pd.DataFrame(),
    "records_received": 0,
    "replay_model": None,
    "replay_error": None,
    "last_replay_tick": None,
    "replay_source": None,
    "replay_dataset_dir": None,
    "active_replay_source": None,
    "active_replay_directory": None,
    "selected_replay_source": "Real Dataset Replay",
    "selected_dataset_directory": str(DATASET_DIR),
    "replay_step_size": 1,
    "replay_interval_seconds": 1,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


st.title("Live CSI Data Monitor")
st.caption(
    "A session-scoped, timer-driven CSI replay. No background worker or alternate data-source "
    "fallback is used."
)

mode = st.radio(
    "Data source",
    ["Real Dataset Replay", SYNTHETIC_PROVENANCE],
    index=["Real Dataset Replay", SYNTHETIC_PROVENANCE].index(
        st.session_state.selected_replay_source
    ),
    horizontal=True,
    help=(
        "Real Dataset Replay accepts only unmarked CSI files. Synthetic Demonstration Dataset "
        "accepts only files verified against the synthetic provenance manifest."
    ),
    key="source_mode_widget",
    on_change=_persist_source_selection,
)
dataset_dir = st.text_input(
    "WiMANS dataset directory",
    value=st.session_state.selected_dataset_directory,
    help="The loader searches below this folder for annotation.csv and matching CSI files.",
    key="dataset_directory_widget",
    on_change=_persist_dataset_directory,
)

previous_source = st.session_state.active_replay_source
previous_directory = st.session_state.active_replay_directory
if previous_source is not None and (
    previous_source != mode or previous_directory != dataset_dir
):
    replay = st.session_state.replay
    if replay:
        replay.stop()
    st.session_state.replay = None
    st.session_state.replay_status = "Stopped"
    st.session_state.replay_model = None
    st.session_state.live_records = pd.DataFrame()
    st.session_state.records_received = 0
    st.session_state.last_replay_tick = None
    st.session_state.replay_error = None
st.session_state.active_replay_source = mode
st.session_state.active_replay_directory = dataset_dir

manifest_path = Path(dataset_dir) / "synthetic_csi_manifest.json"
annotation_path = Path(dataset_dir) / "annotation.csv"
inspection = cached_dataset_inspection(
    dataset_dir,
    _file_mtime(manifest_path),
    _file_mtime(annotation_path),
)

overview_columns = st.columns(4)
overview_columns[0].metric("Annotations found", f"{inspection['record_count']:,}")
overview_columns[1].metric("CSI files found", f"{inspection['csi_files']:,}")
overview_columns[2].metric("Label-matched records", f"{inspection['matched_records']:,}")
overview_columns[3].metric("Dataset provenance", inspection["provenance"])
st.caption(
    f"Genuine CSI matches: {inspection['real_matched_records']:,} · "
    f"Checksum-verified synthetic matches: {inspection['synthetic_matched_records']:,}"
)

if inspection["synthetic_manifest_error"]:
    st.error(inspection["synthetic_manifest_error"])
if inspection["provenance_mismatch_files"]:
    st.error(
        f"{inspection['provenance_mismatch_files']} CSI file(s) differ from the hashes in the "
        "synthetic manifest. They are not treated as either verified synthetic or genuine data."
    )

if mode == "Real Dataset Replay":
    if inspection["real_matched_records"]:
        st.success(
            f"{inspection['real_matched_records']:,} annotation IDs match unmarked CSI files. "
            "The first record will be validated before replay starts."
        )
    else:
        st.warning(
            "Real replay is unavailable: annotation labels may exist, but no genuine CSI "
            "measurements are available. Synthetic files are excluded from this mode."
        )
        st.info("Expected dataset structure:")
        st.code(inspection["expected_structure"], language="text")
        if inspection["synthetic_matched_records"]:
            st.caption(
                "Synthetic demonstration files are present. Select "
                "**Synthetic Demonstration Dataset** to use them; they are not real Wi-Fi measurements."
            )
else:
    if inspection["synthetic_matched_records"]:
        st.error("SYNTHETIC CSI DATA – NOT REAL WIFI MEASUREMENTS")
        st.success(
            f"{inspection['synthetic_matched_records']:,} annotation-matched generated records "
            "are verified by the provenance manifest."
        )
    else:
        st.warning("No verified synthetic CSI records are available.")
        st.code("python -m core.synthetic_dataset", language="powershell")
        st.caption(
            "This command creates 90 small amplitude-only demonstration files. It does not "
            "change annotation.csv or create original Wi-Fi measurements."
        )

start_col, pause_col, stop_col, step_col, refresh_col = st.columns([1, 1, 1, 1.35, 1.65])
with step_col:
    records_per_step = st.slider(
        "Step Size",
        min_value=1,
        max_value=10,
        value=st.session_state.replay_step_size,
        key="step_size_widget",
        on_change=_persist_step_size,
        help="Number of matched CSI records processed on each replay update.",
    )
with refresh_col:
    refresh_seconds = st.slider(
        "Replay Refresh Interval (s)",
        min_value=1,
        max_value=10,
        value=st.session_state.replay_interval_seconds,
        key="refresh_interval_widget",
        on_change=_persist_refresh_interval,
        help="Time between Streamlit updates while replay is running.",
    )

can_start = (
    inspection["real_matched_records"] > 0
    and not inspection["synthetic_manifest_error"]
    and inspection["provenance_mismatch_files"] == 0
    if mode == "Real Dataset Replay"
    else inspection["synthetic_matched_records"] > 0
    and not inspection["synthetic_manifest_error"]
    and inspection["provenance_mismatch_files"] == 0
)
status_now = st.session_state.replay_status
with start_col:
    start = st.button(
        "Resume" if status_now == "Paused" else "Start",
        disabled=not can_start or status_now == "Running",
        use_container_width=True,
        help="Start a single replay session, or continue a paused session without resetting its position.",
    )
with pause_col:
    pause = st.button(
        "Pause",
        disabled=status_now != "Running",
        use_container_width=True,
        help="Freeze record processing and charts while preserving the replay cursor.",
    )
with stop_col:
    stop = st.button(
        "Stop",
        disabled=st.session_state.replay is None,
        use_container_width=True,
        help="End the replay session and clear its live history and counters.",
    )

state_changed = False
if start:
    state_changed = True
    current_replay = st.session_state.replay
    can_resume = (
        current_replay is not None
        and st.session_state.replay_status == "Paused"
        and st.session_state.replay_source == mode
        and st.session_state.replay_dataset_dir == dataset_dir
    )
    if can_resume:
        current_replay.start()
        st.session_state.replay_status = "Running"
        st.session_state.last_replay_tick = None
    else:
        source_kind = "synthetic" if mode == SYNTHETIC_PROVENANCE else "real"
        try:
            frame = load_replay_index(dataset_dir, source_kind, limit=500)
            replay = DatasetReplay(frame)
            replay.start()
            model = load_model(MODEL_DIR / "physcape_rf.joblib")
            st.session_state.replay = replay
            st.session_state.replay_status = "Running"
            st.session_state.replay_source = mode
            st.session_state.replay_dataset_dir = dataset_dir
            st.session_state.replay_model = (
                model if model_supports_features(model) else None
            )
            st.session_state.live_records = pd.DataFrame()
            st.session_state.records_received = 0
            st.session_state.last_replay_tick = None
            st.session_state.replay_error = None
        except (OSError, ValueError, TypeError) as exc:
            st.session_state.replay = None
            st.session_state.replay_status = "Stopped"
            st.session_state.replay_model = None
            st.session_state.replay_error = str(exc)

if pause:
    state_changed = True
    replay = st.session_state.replay
    if replay is not None and st.session_state.replay_status == "Running":
        replay.pause()
        st.session_state.replay_status = "Paused"

if stop:
    state_changed = True
    replay = st.session_state.replay
    if replay is not None:
        replay.stop()
    st.session_state.replay = None
    st.session_state.replay_model = None
    st.session_state.replay_status = "Stopped"
    st.session_state.live_records = pd.DataFrame()
    st.session_state.records_received = 0
    st.session_state.last_replay_tick = None
    st.session_state.replay_error = None

if state_changed:
    st.rerun()

if st.session_state.replay_error:
    st.error(f"Replay could not process CSI: {st.session_state.replay_error}")

if st.session_state.replay_status == "Running":
    refresh_count = st_autorefresh(
        interval=refresh_seconds * 1000,
        key="physcape_replay_autorefresh",
    )
    try:
        process_replay_tick(
            st.session_state,
            refresh_count,
            records_per_step,
            database=get_database(),
        )
    except (OSError, ValueError, TypeError, KeyError, sqlite3.Error) as exc:
        replay = st.session_state.replay
        if replay:
            replay.pause()
        st.session_state.replay_status = "Error"
        st.session_state.replay_error = str(exc)
        st.error(f"Replay stopped because CSI processing failed: {exc}")

records = st.session_state.live_records
status = st.session_state.replay_status
status_column, source_column, count_column, model_column = st.columns(4)
status_column.metric("Replay Status", status)
source_column.metric("Selected Source", mode)
count_column.metric(
    "Records Received",
    st.session_state.records_received,
    help="Total records successfully preprocessed and processed during this replay session.",
)
model_column.metric(
    "Compatible ML Model",
    "Loaded" if st.session_state.replay_model else "Not available",
    help="A trained model is compatible when its saved feature schema matches this replay.",
)

if status == "Running":
    st.caption(
        "Auto-refresh is active. Each timer tick processes at most the selected Step Size; "
        "no worker thread or second replay engine is started."
    )
elif status == "Paused":
    st.caption("Replay is paused. Resume continues at the next unprocessed CSI record.")
elif status == "Completed":
    st.caption("All matched records were processed once. Start begins a fresh replay session.")
elif status == "Error":
    st.caption("Replay stopped on a processing error; inspect the error above before restarting.")
else:
    st.caption("Replay is stopped. Select a source with valid matched CSI files and start.")

if not records.empty:
    latest = records.iloc[0]
    latest_class = (
        latest.get("predicted_class")
        or latest.get("occupancy_class_if_available")
        or "Unavailable"
    )
    class_origin = (
        "Model prediction"
        if latest.get("predicted_class")
        else "Annotation label"
        if latest.get("occupancy_class_if_available")
        else "Unavailable"
    )
    st.subheader("Latest processed record")
    metric_a, metric_b, metric_c = st.columns(3)
    metric_a.metric("Occupancy Class", latest_class)
    metric_b.metric("Class Origin", class_origin)
    metric_c.metric("Source Record", latest.get("source_record_id") or "Not supplied")
    confidence = latest.get("prediction_confidence")
    if confidence is not None and pd.notna(confidence):
        st.caption(
            f"Model probability confidence: {confidence:.3f}. "
            "This is not evaluation accuracy."
        )
    st.caption(
        f"Replay/receipt time: {latest.get('timestamp') or 'not supplied'} "
        f"({latest.get('timestamp_type', 'dataset timestamp unavailable')})"
    )

    measurements = [
        ("Amplitude mean", "amplitude_mean"),
        ("Amplitude variance", "amplitude_variance"),
        ("Amplitude standard deviation", "amplitude_std"),
        ("Spectral entropy", "spectral_entropy"),
        ("Amplitude fluctuation", "fluctuation"),
        ("Phase variance", "phase_variance"),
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
                    x=records["replay_sequence"].iloc[::-1],
                    y=records[column].iloc[::-1],
                    mode="lines+markers",
                    name=label,
                )
            )
        chart.update_layout(
            title="Processed CSI feature history",
            xaxis_title="Replay record",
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
