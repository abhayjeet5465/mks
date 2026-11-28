import json

import streamlit as st

from common import OUT, apply, ctx, download


def page():
    d, sel = ctx()
    st.title("Data download")
    st.caption("Filtered by the sidebar where it applies.")
    f = apply(d["fc"], sel)
    h = apply(d["hist"], sel)
    r = apply(d["register"], sel, {"Customer_Name": "Customer"})
    a, b = st.columns(2)
    with a:
        st.subheader("Forecast")
        st.write(f"{len(f):,} rows (P10/P50/P90, price, revenue, method, drivers)")
        download(f, "forecast_filtered.csv")
        st.subheader("Submission")
        st.write("Exactly the competition format, all 58,219 rows")
        st.download_button("Download submission.csv", (OUT / "submission.csv").read_bytes(), file_name="submission.csv")
        st.subheader("Clean history")
        st.write(f"{len(h):,} rows (shipped, demand, model target, flags)")
        download(h, "history_filtered.csv")
    with b:
        st.subheader("Anomaly register")
        st.write(f"{len(r):,} rows")
        download(r, "anomaly_register_filtered.csv")
        st.subheader("Data-quality report")
        download(d["dq"], "dq_report.csv")
        st.download_button("Download dq_report.json", json.dumps(d["dq"].to_dict("records"), indent=1),
                           file_name="dq_report.json")
        st.subheader("Backtest metrics")
        download(d["bt_metrics"], "backtest_metrics.csv")
