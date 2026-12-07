import streamlit as st
from core.thingspeak_client import fetch_latest

st.title("System Documentation")

tab1, tab2, tab3 = st.tabs(["Overview", "WiMANS setup", "ThingSpeak"])
with tab1:
    st.markdown("""
### Architecture
CSI datasets -> preprocessing -> feature extraction -> Random Forest -> temporal smoothing -> SQLite -> spatial demonstration dashboard

### Scope
PHYSCAPE is a software-only research prototype. It does not establish that WiMANS records are tied to physical building zones.
Zone assignments on the spatial page are explicitly simulated.
The spatial page is a cutaway 3D demonstration; virtual node indicators are not physical sensors.
Occupancy counts, RSSI, and zone-level confidence are omitted when not available or calculated.

### Known limitations
- No ESP32 or Raspberry Pi is connected.
- WiMANS environment and occupant annotations are not reliable zone ground truth.
- Phase and RSSI are only shown when present in source data.
- Accuracy is reported only from the actual evaluation split.
""")
with tab2:
    st.markdown("""
### WiMANS preparation
1. The authentic annotation file is stored at `data/raw/dataset/annotation.csv`; it contains 11,286 annotation rows.
2. The public GitHub repository does not include CSI recordings. Its README links the full 52.9 GB dataset archive on Kaggle.
3. Sign into Kaggle, accept the dataset terms, and download the archive from https://www.kaggle.com/datasets/shuokanghuang/wimans
4. Extract its contents under `data/raw/dataset/`. The expected paths are `wifi_csi/amp/*.npy` or `wifi_csi/mat/*.mat`.
5. In Live CSI Data Monitor, select `data/raw/dataset` and confirm CSI files and label matches are nonzero before starting real replay.

The application reads only `.npy` and `.mat` CSI inputs and never processes the accompanying video. Annotation-only records are not treated as signal measurements.
""")
with tab3:
    st.markdown("Set environment variables before launching:")
    st.code("set THINGSPEAK_CHANNEL_ID=your_channel_id\nset THINGSPEAK_READ_API_KEY=your_read_key", language="powershell")
    channel = st.text_input("Channel ID", value="")
    key = st.text_input("Read API key", value="", type="password")
    if st.button("Fetch latest records"):
        frame, error = fetch_latest(channel or None, key or None)
        if error:
            st.warning(error)
        elif frame is None or frame.empty:
            st.info("The channel returned no feeds.")
        else:
            st.success(f"Received {len(frame)} ThingSpeak feeds")
            st.dataframe(frame, use_container_width=True)
