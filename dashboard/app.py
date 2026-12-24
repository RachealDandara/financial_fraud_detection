"""Run with streamlit run dashboard/app.py from the repository root."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import streamlit as st

from dashboard.evidence import methodology, performance
from dashboard.operations import exposure, overview, simulator
from dashboard.ui import navigation
from dashboard.policy import LOCAL

st.set_page_config(page_title="Fraud analytics | Racheal Dandara", layout="wide")
pages = {"Executive overview": overview, "Exposure patterns": exposure,
         "Cost simulator": simulator, "Model performance": performance,
         "Methodology": methodology}

try:
    page = navigation()
    if not LOCAL:
        st.sidebar.info("Portfolio snapshot · Precomputed results with grouped case counts.")
    pages[page]()
except FileNotFoundError as error:
    st.error(f"Missing {Path(error.filename).name}. See the README for report setup.")

st.divider()
st.caption("Racheal Dandara  ·  Personal data science portfolio project  ·  Historical analysis")
