"""Every dashboard view renders without exceptions, with no filters and with filters set (AppTest)."""
import pytest
from streamlit.testing.v1 import AppTest

VIEWS = ["overview", "insights", "datahealth", "explorer", "anomalies", "stockouts", "macro", "accuracy", "explainer",
         "lifecycle", "procurement", "exceptions", "download"]
FILTERS = {"Product_Family": ["Electrical Assemblies"], "Region": ["India", "Europe"]}

SCRIPT = """
import sys
sys.path.insert(0, {app!r})
import streamlit as st
from views import {view}
st.session_state["sel"] = {sel!r}
{view}.page()
"""


@pytest.mark.parametrize("sel", [{}, FILTERS], ids=["no-filters", "filters"])
@pytest.mark.parametrize("view", VIEWS)
def test_view_renders(view, sel):
    from pathlib import Path
    app = str(Path(__file__).resolve().parents[1] / "app")
    at = AppTest.from_string(SCRIPT.format(app=app, view=view, sel=sel), default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
