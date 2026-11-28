import json

import pandas as pd
import plotly.express as px
import streamlit as st

from common import NAVY, ORANGE, ctx, fmt


def page():
    d, _ = ctx()
    st.title("Data health")
    dq, rp = d["dq"], d["raw_profile"]
    c = st.columns(4)
    c[0].metric("Issue types logged", len(dq))
    c[1].metric("Row-level fixes", fmt(dq.rows_affected.sum()))
    c[2].metric("Raw rows", f"{rp['rows']:,}")
    c[3].metric("Clean Date-SKU-Region rows", f"{rp['after']['rows']:,}")

    st.subheader("Issues by file (rows affected, log scale)")
    fig = px.bar(dq.sort_values("rows_affected"), x="rows_affected", y="issue", color="file", orientation="h",
                 log_x=True, height=max(420, 18 * len(dq)), hover_data=["action", "example"])
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), yaxis_title=None, xaxis_title="Rows affected (log)",
                      legend=dict(orientation="h", y=-0.08))
    st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Before vs after cleaning")
        keys = [("rows", "Rows"), ("duplicate_record_ids", "Duplicate Record_IDs"), ("date_formats", "Date formats"),
                ("region_labels", "Region labels"), ("channel_labels", "Channel labels"),
                ("customer_labels", "Customer labels"), ("sku_labels", "SKU labels"), ("missing_region", "Missing region"),
                ("missing_family", "Missing family"), ("missing_description", "Missing description"),
                ("missing_units", "Missing units"), ("negative_units", "Negative units")]
        st.dataframe(pd.DataFrame([{"Check": lab, "Raw": rp[k], "Clean": rp["after"][k]} for k, lab in keys]),
                     hide_index=True, use_container_width=True)
        st.caption("Clean missing units = rows kept as unknown (gaps), never zero (rule 3).")
    with right:
        st.subheader("Units per year: raw vs clean")
        yrs = sorted(rp["units_by_year"])
        y = pd.DataFrame({"Year": yrs, "Raw (as recorded)": [rp["units_by_year"][k] for k in yrs],
                          "Clean": [rp["after"]["units_by_year"].get(k, 0) for k in yrs]}).melt("Year")
        fig = px.bar(y, x="Year", y="value", color="variable", barmode="group", height=380,
                     color_discrete_map={"Raw (as recorded)": "#8c8c8c", "Clean": NAVY})
        fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.2), yaxis_title="Units",
                          legend_title=None)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Raw totals include x10/x100 unit errors and duplicates; clean totals are reconciled against revenue.")

    st.subheader("Issue register")
    cat = st.multiselect("Category", sorted(dq.category.unique()), default=sorted(dq.category.unique()))
    st.dataframe(dq[dq.category.isin(cat)], hide_index=True, use_container_width=True, height=420)
    st.download_button("Download DQ report (JSON)", json.dumps(dq.to_dict("records"), indent=1),
                       file_name="dq_report.json", mime="application/json")
