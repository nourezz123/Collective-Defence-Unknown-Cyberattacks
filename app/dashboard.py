"""Collective defence demo.  Run:  streamlit run app/dashboard.py

Shows the demo page (demo/template.html) full screen, filled with the numbers in results/ by scripts/build_demo.py.
It REPLAYS held-out test flows that the experiments scored and saved. It is not a live packet capture.
The same page also works without Streamlit or internet: open demo/index.html in a browser."""
import sys
from pathlib import Path
import streamlit as st
import streamlit.components.v1 as components

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_demo

st.set_page_config(page_title="Collective defence demo", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"], footer {display: none !important}
[data-testid="stAppViewContainer"], [data-testid="stMain"] {overflow: hidden !important}
.block-container, [data-testid="stMainBlockContainer"] {padding: 0 !important; max-width: none !important}
[data-testid="stVerticalBlock"] {gap: 0 !important}
iframe {position: fixed; inset: 0; width: 100vw !important; height: 100vh !important; border: 0; z-index: 10}
</style>""", unsafe_allow_html=True)


@st.cache_data(show_spinner="Loading the results")
def page(stamp):
    return build_demo.render()


files = [build_demo.DEMO / "template.html", *build_demo.RES.glob("*.csv")]
components.html(page(max(f.stat().st_mtime for f in files)), height=800, scrolling=False)
