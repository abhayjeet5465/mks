"""Celeris Demand Control Tower. Run: streamlit run app/Home.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

st.set_page_config(page_title="Celeris Demand Control Tower", page_icon="📈", layout="wide")

from common import load, sidebar_filters  # noqa: E402
from views import (accuracy, anomalies, datahealth, download, exceptions, explainer, explorer, insights,  # noqa: E402
                   lifecycle, macro, overview, procurement, stockouts)

st.markdown("""<style>
div[data-testid="stMetricValue"] {font-size: 1.5rem;}
.card {border:1px solid rgba(128,128,128,.25); border-left:4px solid #e07b00; border-radius:6px; padding:.7rem .9rem; margin-bottom:.6rem;}
.card h4 {margin:0 0 .3rem 0; font-size:1rem;}
.small {font-size:.85rem; opacity:.8;}
</style>""", unsafe_allow_html=True)

d = load()
st.session_state["sel"] = sidebar_filters(d)
st.sidebar.markdown("---")
st.sidebar.caption("History = navy · Forecast = orange · Band = P10-P90. All numbers are read from pipeline outputs.")

P = lambda f, t, u, i: st.Page(f, title=t, url_path=u, icon=i)  # noqa: E731
nav = st.navigation({
    "Overview": [P(overview.page, "Executive overview", "overview", "🏠"), P(insights.page, "Insights", "insights", "💡")],
    "Training data": [P(datahealth.page, "Data health", "data-health", "🧹"),
                      P(explorer.page, "Demand explorer", "explorer", "🔎"),
                      P(anomalies.page, "Anomaly monitor", "anomalies", "⚠️"),
                      P(stockouts.page, "Stockouts & lost sales", "stockouts", "📦"),
                      P(macro.page, "Macro lead/lag & what-if", "macro", "🌐")],
    "Prediction": [P(accuracy.page, "Forecast & accuracy", "accuracy", "🎯"),
                   P(explainer.page, "Forecast explainer", "explainer", "🧠"),
                   P(lifecycle.page, "Lifecycle & EV shift", "lifecycle", "🔄"),
                   P(procurement.page, "Procurement plan (P90)", "procurement", "🏭"),
                   P(exceptions.page, "Planner exceptions", "exceptions", "🚩"),
                   P(download.page, "Data download", "download", "⬇️")],
})
nav.run()
