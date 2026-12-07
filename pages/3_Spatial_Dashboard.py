from datetime import datetime

import pandas as pd
import streamlit as st

from core.spatial_engine import ZONES, demo_zone_rows
from core.spatial_visualization import CLASS_COLORS, build_spatial_figure


st.title("Spatial Intelligence Dashboard")
st.warning(
    "SIMULATED DEMONSTRATION DATA — Zone assignments, occupancy states, virtual nodes, "
    "and coverage rings are simulated. They are not actual measured zone readings."
)
st.caption(
    "No physical ESP32 nodes are connected. Occupancy counts, RSSI, and zone-level "
    "model confidence are not available and are not represented as measured data."
)

zone_rows = demo_zone_rows()
readings = {row["zone_id"]: row for row in zone_rows}
occupied_zones = sum(
    row.get("occupancy_class") not in {"Empty", "Unknown", None}
    for row in zone_rows
)
high_density_zones = sum(row.get("occupancy_class") == "High" for row in zone_rows)

metric_columns = st.columns(4)
metric_columns[0].metric("Total Zones", len(ZONES))
metric_columns[1].metric("Occupied Zones", occupied_zones)
metric_columns[2].metric("High-Density Zones", high_density_zones)
metric_columns[3].metric("System Status", "Demo only")

view_column, reset_column, timestamp_column = st.columns([1.4, 1, 1.4])
with view_column:
    view_mode = st.radio(
        "Floor plan view",
        ["3D Isometric", "2D Top-Down"],
        horizontal=True,
        key="spatial_view_mode",
    )
with reset_column:
    if "spatial_camera_reset" not in st.session_state:
        st.session_state.spatial_camera_reset = 0
    if st.button("Reset camera", disabled=view_mode != "3D Isometric"):
        st.session_state.spatial_camera_reset += 1
with timestamp_column:
    updated_at = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    st.caption(f"Dashboard refreshed: {updated_at}")

figure = build_spatial_figure(
    zone_rows,
    view_mode=view_mode,
    reset_token=st.session_state.spatial_camera_reset,
)
st.plotly_chart(
    figure,
    use_container_width=True,
    config={
        "displaylogo": False,
        "responsive": True,
        "scrollZoom": True,
    },
    key=f"spatial-digital-twin-{view_mode}-{st.session_state.spatial_camera_reset}",
)

legend_columns = st.columns(4)
for column, (occupancy, color) in zip(legend_columns, CLASS_COLORS.items()):
    if occupancy == "Unknown":
        continue
    column.markdown(
        f'<span style="display:inline-block;width:11px;height:11px;border-radius:50%;'
        f'background:{color};margin-right:8px"></span><b>{occupancy}</b>',
        unsafe_allow_html=True,
    )

st.subheader("Zone-wise status")
zone_status = []
for index, zone in enumerate(ZONES, start=1):
    reading = readings.get(zone["zone_id"], {})
    count = reading.get("occupancy_count")
    zone_status.append({
        "Zone": zone["zone_id"],
        "Occupancy (simulated)": reading.get("occupancy_class", "Unknown"),
        "Occupancy count": count if count is not None else "Not available",
        "Capacity (demo)": reading.get("capacity", zone["capacity"]),
        "Virtual node": f"SIM-N{index:02d}",
        "RSSI": "Not available",
        "Connection": "Simulated; no physical sensor",
        "Source": reading.get("data_source", "Unavailable"),
    })
st.dataframe(pd.DataFrame(zone_status), use_container_width=True, hide_index=True)
