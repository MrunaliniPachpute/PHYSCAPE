from pathlib import Path

import pandas as pd
import streamlit as st

from config import DATASET_DIR, MODEL_DIR, ZONES
from core.data_loader import inspect_dataset
from core.model_training import load_model


st.set_page_config(page_title="PHYSCAPE Home", page_icon="📡", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background: #0b1220; color: #e6edf7; }
    [data-testid="stSidebar"] { background: #111827; border-right: 1px solid #23304a; }
    [data-testid="stMetric"] {
        background: #172033; border: 1px solid #263450; border-radius: 12px;
        padding: 14px;
    }
    .block-container { padding-top: 1.7rem; }
    .home-hero {
        padding: 1.5rem 1.7rem; border: 1px solid #263450; border-radius: 16px;
        background: linear-gradient(120deg, #16243a, #111827);
    }
    .home-muted { color: #9eacc2; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=30)
def cached_dataset_inspection(dataset_dir, _annotation_mtime, _manifest_mtime):
    return inspect_dataset(dataset_dir)


def _file_mtime(path):
    try:
        return Path(path).stat().st_mtime_ns
    except OSError:
        return None


def render_home():
    inspection = cached_dataset_inspection(
        str(DATASET_DIR),
        _file_mtime(DATASET_DIR / "annotation.csv"),
        _file_mtime(DATASET_DIR / "synthetic_csi_manifest.json"),
    )
    records = st.session_state.get("live_records", pd.DataFrame())
    model_path = MODEL_DIR / "physcape_rf.joblib"
    model = load_model(model_path)
    selected_source = st.session_state.get(
        "selected_replay_source",
        "Real Dataset Replay",
    )

    st.markdown(
        """
        <div class="home-hero">
          <h1>PHYSCAPE Home</h1>
          <p class="home-muted">Privacy-preserving Wi-Fi CSI occupancy intelligence</p>
          <p>Process real CSI records locally, evaluate an occupancy classifier, and demonstrate
          the intended multi-zone architecture without implying that simulated zone readings
          are measured data.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Software prototype • No ESP32/Raspberry Pi sensors are connected")
    st.divider()

    if inspection["synthetic_matched_records"]:
        dataset_status = (
            f"{inspection['synthetic_matched_records']:,} synthetic demo CSI records"
        )
    elif inspection["real_matched_records"]:
        dataset_status = f"{inspection['real_matched_records']:,} genuine CSI matches"
    elif inspection["annotation_available"]:
        dataset_status = f"{inspection['record_count']:,} labels; no CSI files"
    else:
        dataset_status = "Dataset not found"

    model_status = (
        f"Loaded • {model['training_source']}"
        if model
        else "Not available"
    )
    latest = records.iloc[0] if not records.empty else None
    latest_class = "No replay records"
    if latest is not None:
        latest_class = (
            latest.get("predicted_class")
            or latest.get("occupancy_class_if_available")
            or "Class unavailable"
        )
        if latest.get("occupancy_class_if_available") and not latest.get("predicted_class"):
            latest_class += " (annotation/demo label)"

    first, second, third, fourth = st.columns(4)
    first.metric("System Status", "Ready")
    second.metric("WiMANS Data", dataset_status)
    third.metric("ML Model", model_status)
    fourth.metric("Configured Zones", len(ZONES))

    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Current data status")
        st.write(f"**Selected source:** {selected_source}")
        st.write(
            f"**Dataset provenance:** {inspection['provenance']} · "
            f"real matches {inspection['real_matched_records']:,} · "
            f"synthetic matches {inspection['synthetic_matched_records']:,}"
        )
        st.write(f"**Latest occupancy:** {latest_class}")
        st.write(f"**Latest records in this session:** {len(records):,}")
        if inspection["error"]:
            st.warning(inspection["error"])
        if model_path.exists() and model is None:
            st.info("A saved model artifact without source metadata is present but is not loaded.")
    with right:
        st.subheader("Submission scope")
        st.write("The real-data pipeline is dataset-level. WiMANS does not establish reliable building-zone ground truth.")
        st.write("The 4-zone floor plan is a separate **simulated demonstration layer**.")

    st.divider()
    st.subheader("Application modules")
    st.caption("Open a module below. Recommendations and System Documentation remain separate pages.")
    card_pages = [
        (PAGE_LIVE, "Live CSI Data Monitor", "Replay real WiMANS CSI when signals are available, or choose a labelled demo stream.", "📡"),
        (PAGE_ML, "ML Model & Signal Processing", "Train and review the Random Forest using an explicit data source.", "🧠"),
        (PAGE_SPATIAL, "Spatial Intelligence Dashboard", "Explore the simulated 3D four-zone building digital twin.", "🗺️"),
        (PAGE_RECOMMENDATIONS, "Intelligent Recommendations", "Review source-labelled recommendations for the spatial demonstration.", "💡"),
        (PAGE_DOCUMENTATION, "System Documentation", "Find dataset setup, architecture, provenance, and limitations.", "📘"),
    ]
    for row_start in (0, 3):
        columns = st.columns(3)
        for column, item in zip(columns, card_pages[row_start:row_start + 3]):
            page, title, description, icon = item
            with column:
                with st.container(border=True):
                    st.markdown(f"### {icon} {title}")
                    st.caption(description)
                    st.page_link(page, label="Open module", icon=":material/arrow_forward:")


PAGE_HOME = st.Page(
    render_home,
    title="PHYSCAPE Home",
    icon="🏠",
    url_path="home",
    default=True,
)
PAGE_LIVE = st.Page(
    "pages/1_Live_CSI_Data.py",
    title="Live CSI Data Monitor",
    icon="📡",
    url_path="live-csi",
)
PAGE_ML = st.Page(
    "pages/2_ML_Model.py",
    title="ML Model & Signal Processing",
    icon="🧠",
    url_path="ml-model",
)
PAGE_SPATIAL = st.Page(
    "pages/3_Spatial_Dashboard.py",
    title="Spatial Intelligence Dashboard",
    icon="🗺️",
    url_path="spatial-dashboard",
)
PAGE_RECOMMENDATIONS = st.Page(
    "pages/4_Recommendations.py",
    title="Intelligent Recommendations",
    icon="💡",
    url_path="recommendations",
)
PAGE_DOCUMENTATION = st.Page(
    "pages/5_System_Documentation.py",
    title="System Documentation",
    icon="📘",
    url_path="documentation",
)

navigation = st.navigation(
    [
        PAGE_HOME,
        PAGE_LIVE,
        PAGE_ML,
        PAGE_SPATIAL,
        PAGE_RECOMMENDATIONS,
        PAGE_DOCUMENTATION,
    ],
    position="sidebar",
)
navigation.run()
