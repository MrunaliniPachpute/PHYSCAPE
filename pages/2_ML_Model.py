import pandas as pd
import plotly.express as px
import streamlit as st

from config import DATASET_DIR, MODEL_DIR
from core.data_loader import generate_synthetic, inspect_dataset, load_wimans_records
from core.model_training import load_model, train_model
from core.prediction import predict_record


@st.cache_data(ttl=120)
def cached_dataset_inspection(dataset_dir):
    return inspect_dataset(dataset_dir)


st.title("ML Model & Signal Processing")
st.caption("Metrics are calculated from the selected source's held-out evaluation records.")

inspection = cached_dataset_inspection(str(DATASET_DIR))
annotation_col, csi_col, matched_col = st.columns(3)
annotation_col.metric("WiMANS annotations", f"{inspection['record_count']:,}")
csi_col.metric("CSI files", f"{inspection['csi_files']:,}")
matched_col.metric("Matched samples", f"{inspection['matched_records']:,}")

real_col, demo_col = st.columns(2)
with real_col:
    if st.button("Train on real WiMANS CSI", use_container_width=True):
        if not inspection["usable_records"]:
            st.error(
                "Real-data training is unavailable because no CSI files match the annotations. "
                + (inspection["error"] or inspection["expected_structure"])
            )
        else:
            try:
                frame = load_wimans_records(
                    DATASET_DIR,
                    limit=max(1, inspection["record_count"]),
                )
                result = train_model(frame, MODEL_DIR / "physcape_rf.joblib", "Dataset Replay")
            except (OSError, ValueError) as exc:
                st.error(f"Could not train from real WiMANS CSI: {exc}")
            else:
                if result is None:
                    st.error("There were not enough valid labelled CSI records for a stratified model evaluation.")
                else:
                    st.session_state.ml_result = result
                    st.success("Trained and saved a real WiMANS dataset-level model.")
with demo_col:
    if st.button("Train synthetic demonstration model", use_container_width=True):
        demo_frame = generate_synthetic(limit=240)
        result = train_model(
            demo_frame,
            MODEL_DIR / "physcape_rf.joblib",
            "Synthetic Demo",
        )
        if result is None:
            st.error("Synthetic demonstration training failed to produce an evaluation.")
        else:
            st.session_state.ml_result = result
            st.success("Trained a model on simulated data. Its metrics are not real-dataset performance.")

model = st.session_state.get("ml_result")
if model is None:
    model = load_model(MODEL_DIR / "physcape_rf.joblib")

st.subheader("Processing pipeline")
st.write(
    "CSI sample matching → finite-value handling → Hampel filtering → Butterworth "
    "low-pass filtering → amplitude feature extraction → median imputation → "
    "class-balanced Random Forest"
)

if not model:
    st.info("No provenance-verified trained model is available. The existing model file is ignored if it lacks source metadata.")
else:
    st.info(
        f"Model source: **{model['training_source']}** · "
        f"Evaluation: {model['evaluation_method']} · "
        f"Training samples: {model['training_samples']:,} · "
        f"Test samples: {model['test_samples']:,}"
    )
    if model["training_source"] == "Synthetic Demo":
        st.warning("These are synthetic-demo evaluation metrics; they do not represent WiMANS performance.")
    metric_a, metric_b, metric_c, metric_d = st.columns(4)
    metric_a.metric("Accuracy", f"{model['accuracy'] * 100:.2f}%")
    metric_b.metric("Macro Precision", f"{model['precision'] * 100:.2f}%")
    metric_c.metric("Macro Recall", f"{model['recall'] * 100:.2f}%")
    metric_d.metric("Macro F1", f"{model['macro_f1'] * 100:.2f}%")

    labels = model["labels"]
    matrix = px.imshow(
        model["confusion_matrix"],
        text_auto=True,
        x=labels,
        y=labels,
        labels={"x": "Predicted", "y": "Actual", "color": "Count"},
        color_continuous_scale="Blues",
    )
    matrix.update_layout(template="plotly_dark", paper_bgcolor="#172033", plot_bgcolor="#172033")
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

    live_records = st.session_state.get("live_records", pd.DataFrame())
    if not live_records.empty and model["training_source"] == live_records.iloc[0].get("data_source"):
        latest = live_records.iloc[0].to_dict()
        prediction, confidence = predict_record(model, latest)
        st.subheader("Latest compatible prediction")
        st.metric("Predicted occupancy class", prediction)
        st.caption(f"Model probability confidence: {confidence:.3f}")
