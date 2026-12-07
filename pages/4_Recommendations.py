import pandas as pd
import streamlit as st
from core.recommendation_engine import generate_recommendations
from database.db_manager import DatabaseManager
from config import DATABASE_PATH
from core.spatial_engine import demo_zone_rows

st.title("Intelligent Recommendations")
st.caption("Recommendations use the clearly labelled multi-zone demonstration readings; real WiMANS data have no building-zone ground truth.")

interval = st.slider("Refresh interval (minutes)", 1, 10, 5)
if "recommendation_rows" not in st.session_state:
    st.session_state.recommendation_rows = []

if st.button("Refresh recommendations now"):
    st.session_state.recommendation_rows = generate_recommendations(demo_zone_rows())
    DatabaseManager(DATABASE_PATH).add_recommendations(st.session_state.recommendation_rows)

rows = st.session_state.recommendation_rows
if rows:
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    st.caption("SIMULATED DEMONSTRATION DATA — recommendations are not based on actual zone readings.")
else:
    st.info("No recommendations have been generated. Refresh to evaluate current data.")
