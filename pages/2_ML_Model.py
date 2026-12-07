from pathlib import Path
import sqlite3

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from config import DATASET_DIR, DATABASE_PATH, MODEL_DIR
from core.data_loader import (
    SYNTHETIC_PROVENANCE,
    inspect_dataset,
    load_synthetic_records,
    load_wimans_records,
)
from core.model_training import load_model, model_supports_features, train_model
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


st.title("ML Model & Signal Processing")
st.caption(
    "Held-out evaluation and live replay predictions are separate. Evaluation metrics never "
    "change based on the live stream."
)

manifest_path = DATASET_DIR / "synthetic_csi_manifest.json"
annotation_path = DATASET_DIR / "annotation.csv"
inspection = cached_dataset_inspection(
    str(DATASET_DIR),
    _file_mtime(manifest_path),
    _file_mtime(annotation_path),
)

annotation_col, csi_col, matched_col, provenance_col = st.columns(4)
annotation_col.metric("Annotations", f"{inspection['record_count']:,}")
csi_col.metric("CSI files", f"{inspection['csi_files']:,}")
matched_col.metric("Label-matched records", f"{inspection['matched_records']:,}")
provenance_col.metric("Dataset provenance", inspection["provenance"])
st.caption(
    f"Genuine CSI matches: {inspection['real_matched_records']:,} · "
    f"Verified synthetic matches: {inspection['synthetic_matched_records']:,}"
)

source_choice = st.radio(
    "Training source",
    ["Real WiMANS CSI", SYNTHETIC_PROVENANCE],
    horizontal=True,
    help="Training uses only the explicitly selected provenance; it never falls back to another source.",
)
is_synthetic_source = source_choice == SYNTHETIC_PROVENANCE
training_available = (
    inspection["synthetic_matched_records"] >= 20
    and not inspection["synthetic_manifest_error"]
    and inspection["provenance_mismatch_files"] == 0
    if is_synthetic_source
    else inspection["real_matched_records"] >= 20
    and not inspection["synthetic_manifest_error"]
    and inspection["provenance_mismatch_files"] == 0
)

if is_synthetic_source:
    st.error("SYNTHETIC CSI DATA – NOT REAL WIFI MEASUREMENTS")
    st.caption(
        "The generated amplitudes use annotation labels only for pipeline compatibility. "
        "They are not original WiMANS measurements or evidence of real-world model performance."
    )
else:
    if inspection["real_matched_records"] == 0:
        st.warning(
            "Real CSI training is unavailable: annotation labels exist, but no genuine "
            "CSI measurement files are available. Synthetic files are excluded."
        )
    elif inspection["real_matched_records"] < 20:
        st.warning("At least 20 matched genuine CSI samples are required for held-out training.")

if inspection["synthetic_manifest_error"]:
    st.error(inspection["synthetic_manifest_error"])
if inspection["provenance_mismatch_files"]:
    st.error(
        f"{inspection['provenance_mismatch_files']} CSI file(s) failed synthetic manifest "
        "checksum verification; training is disabled until provenance is resolved."
    )

if st.button(
    "Train and evaluate selected source",
    disabled=not training_available,
    use_container_width=True,
):
    try:
        if is_synthetic_source:
            frame = load_synthetic_records(
                DATASET_DIR,
                limit=inspection["synthetic_matched_records"],
            )
            result = train_model(
                frame,
                MODEL_DIR / "physcape_rf.joblib",
                SYNTHETIC_PROVENANCE,
            )
        else:
            frame = load_wimans_records(
                DATASET_DIR,
                limit=inspection["real_matched_records"],
            )
            result = train_model(frame, MODEL_DIR / "physcape_rf.joblib", "Dataset Replay")
    except (OSError, ValueError, TypeError) as exc:
        st.error(f"Training could not complete: {exc}")
    else:
        if result is None:
            st.error(
                "The selected source did not contain enough labelled, usable records for "
                "a held-out evaluation."
            )
        else:
            st.session_state.ml_result = result
            if st.session_state.get("replay_status") in {"Running", "Paused"}:
                st.session_state.replay_model = (
                    result if model_supports_features(result) else None
                )
            st.success(
                f"Trained on {result['training_samples']:,} records and evaluated on "
                f"{result['test_samples']:,} held-out records."
            )

st.subheader("Processing pipeline")
st.write(
    "CSI file → finite-value validation → Hampel filter → Butterworth low-pass filter → "
    "amplitude feature extraction → training-only median imputation → "
    "class-balanced Random Forest"
)

model = st.session_state.get("ml_result")
if model is None:
    model = load_model(MODEL_DIR / "physcape_rf.joblib")

if not model:
    st.info("No current-schema trained model is available. Train a selected source to create one.")
else:
    if model["synthetic_data"]:
        st.error("TRAINED ON SYNTHETIC DEMONSTRATION DATA")
        st.caption(
            "The synthetic set contains only 90 samples. Its held-out metrics demonstrate the "
            "pipeline and are not statistically reliable real-world performance estimates."
        )
    else:
        st.info("TRAINED ON DATASET CSI — verify the source and annotation provenance before interpreting results.")
    st.caption(
        f"Evaluation: {model['evaluation_method']} · "
        f"Train/test: {model['training_samples']:,}/{model['test_samples']:,} · "
        f"Recording groups: {model['training_groups']:,}/{model['test_groups']:,} · "
        f"Group overlap: {model['group_overlap']}"
    )
    metric_a, metric_b, metric_c, metric_d = st.columns(4)
    metric_a.metric("Held-out Accuracy", f"{model['accuracy'] * 100:.2f}%")
    metric_b.metric("Macro Precision", f"{model['precision'] * 100:.2f}%")
    metric_c.metric("Macro Recall", f"{model['recall'] * 100:.2f}%")
    metric_d.metric("Macro F1", f"{model['macro_f1'] * 100:.2f}%")

    st.subheader("Held-out classification report")
    report = pd.DataFrame(model["classification_report"]).T
    st.dataframe(report, use_container_width=True)
    st.caption(
        "The confusion matrix and classification report use held-out records only. "
        "Live replay predictions are shown separately below."
    )
    matrix = px.imshow(
        model["confusion_matrix"],
        text_auto=True,
        x=model["labels"],
        y=model["labels"],
        labels={"x": "Predicted", "y": "Actual", "color": "Count"},
        color_continuous_scale="Blues",
    )
    matrix.update_layout(
        title="Held-out confusion matrix",
        template="plotly_dark",
        paper_bgcolor="#172033",
        plot_bgcolor="#172033",
    )
    st.plotly_chart(matrix, use_container_width=True)

    classifier = model["pipeline"].named_steps["classifier"]
    importance = pd.DataFrame({
        "Feature": model["feature_names"],
        "Importance": classifier.feature_importances_,
    }).sort_values("Importance", ascending=False)
    st.plotly_chart(
        px.bar(
            importance,
            x="Importance",
            y="Feature",
            orientation="h",
            template="plotly_dark",
            title="Random Forest feature importance",
        ),
        use_container_width=True,
    )

if st.session_state.get("replay_status") == "Running":
    refresh_count = st_autorefresh(
        interval=int(st.session_state.get("replay_interval_seconds", 1)) * 1000,
        key="physcape_replay_autorefresh",
    )
    try:
        process_replay_tick(
            st.session_state,
            refresh_count,
            st.session_state.get("replay_step_size", 1),
            database=get_database(),
        )
    except (OSError, ValueError, TypeError, KeyError, sqlite3.Error) as exc:
        replay = st.session_state.get("replay")
        if replay:
            replay.pause()
        st.session_state.replay_status = "Error"
        st.session_state.replay_error = str(exc)
        st.error(f"Live CSI processing stopped: {exc}")

st.subheader("Live replay predictions")
live_records = st.session_state.get("live_records", pd.DataFrame())
if live_records.empty:
    st.info(
        "No records have been processed in the current replay session. Start replay on the "
        "Live CSI Data Monitor, then open this page to see predictions update."
    )
else:
    current_source = live_records.iloc[0].get("data_source", "Unknown")
    if current_source == SYNTHETIC_PROVENANCE:
        st.error("LIVE SOURCE: SYNTHETIC DEMONSTRATION DATA — NOT REAL WIFI MEASUREMENTS")
    else:
        st.info(f"LIVE SOURCE: {current_source}")
    ordered = live_records.sort_values("replay_sequence").reset_index(drop=True)
    prediction_count = int(ordered["predicted_class"].notna().sum())
    actual_count = int(ordered["occupancy_class_if_available"].notna().sum())
    live_kpis = st.columns(3)
    live_kpis[0].metric("Records received", st.session_state.get("records_received", len(ordered)))
    live_kpis[1].metric("Live predictions", prediction_count)
    live_kpis[2].metric("Annotation labels available", actual_count)
    st.caption(
        "Live predictions and probability confidence are stream outputs. They are not evaluation "
        "metrics and do not alter the held-out results above."
    )

    if prediction_count == 0:
        st.info(
            "No predictions are available yet. Train a model with a compatible feature schema, "
            "then start or resume replay."
        )
    else:
        history = go.Figure()
        if ordered["occupancy_class_if_available"].notna().any():
            history.add_trace(go.Scatter(
                x=ordered["replay_sequence"],
                y=ordered["occupancy_class_if_available"],
                mode="markers+lines",
                name="Annotation label",
            ))
        predicted = ordered.dropna(subset=["predicted_class"])
        history.add_trace(go.Scatter(
            x=predicted["replay_sequence"],
            y=predicted["predicted_class"],
            mode="markers+lines",
            name="Model prediction",
        ))
        history.update_layout(
            title="Actual annotation label vs live prediction",
            xaxis_title="Replay record",
            yaxis_title="Occupancy class",
            yaxis={"categoryorder": "array", "categoryarray": ["Empty", "Low", "Medium", "High"]},
            template="plotly_dark",
            height=360,
            paper_bgcolor="#172033",
            plot_bgcolor="#172033",
        )
        st.plotly_chart(history, use_container_width=True)

        confidence_rows = predicted.dropna(subset=["prediction_confidence"])
        prediction_columns = st.columns(2)
        if not confidence_rows.empty:
            confidence_chart = px.line(
                confidence_rows,
                x="replay_sequence",
                y="prediction_confidence",
                markers=True,
                title="Live model probability confidence",
                template="plotly_dark",
            )
            confidence_chart.update_layout(
                yaxis_title="Probability",
                xaxis_title="Replay record",
                paper_bgcolor="#172033",
                plot_bgcolor="#172033",
            )
            prediction_columns[0].plotly_chart(confidence_chart, use_container_width=True)
        else:
            prediction_columns[0].info("This model does not provide probability estimates.")

        distribution = (
            predicted["predicted_class"]
            .value_counts()
            .reindex(["Empty", "Low", "Medium", "High"], fill_value=0)
            .rename_axis("Predicted class")
            .reset_index(name="Records")
        )
        distribution_chart = px.bar(
            distribution,
            x="Predicted class",
            y="Records",
            title="Live prediction distribution",
            template="plotly_dark",
        )
        distribution_chart.update_layout(
            paper_bgcolor="#172033",
            plot_bgcolor="#172033",
        )
        prediction_columns[1].plotly_chart(distribution_chart, use_container_width=True)
