import pandas as pd
import plotly.express as px
import streamlit as st

from common import NAVY, ORANGE, apply, ctx, download, fmt

Z = {0.90: 1.2816, 0.95: 1.6449}


def page():
    d, sel = ctx()
    st.title("Procurement plan (P90)")
    st.caption("Buy-to-P90 plan per quarter. Safety stock = P90 − P50. Extra for 95% service scales the P50→P90 gap by "
               "z(0.95)/z(0.90) under a normal approximation.")
    f = apply(d["fc"], sel)
    f = f.assign(Quarter=pd.PeriodIndex(f.Date, freq="M").asfreq("Q").astype(str))
    f["safety"] = f.P90 - f.P50
    f["safety95"] = f.safety * Z[0.95] / Z[0.90]
    q = f.groupby(["Quarter", "Product_Family"]).agg(P50_units=("P50", "sum"), P90_units=("P90", "sum"),
                                                     safety_units=("safety", "sum"), safety95_units=("safety95", "sum"),
                                                     P90_usd=("Revenue_P90", "sum"), P50_usd=("Revenue_P50", "sum")).reset_index()
    q["safety_usd"] = q.P90_usd - q.P50_usd
    q["extra_95_usd"] = q.safety_usd * (Z[0.95] / Z[0.90] - 1)
    c = st.columns(4)
    c[0].metric("P90 units (19 months)", fmt(f.P90.sum()))
    c[1].metric("P90 value", fmt(f.Revenue_P90.sum(), True))
    c[2].metric("Safety stock value (P90 − P50)", fmt(q.safety_usd.sum(), True))
    c[3].metric("Extra for 95% service", fmt(q.extra_95_usd.sum(), True))
    fig = px.bar(q, x="Quarter", y="P90_usd", color="Product_Family", height=380)
    fig.update_layout(title="P90 purchase value by quarter and family (USD)", margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=-0.25), yaxis_title="USD")
    st.plotly_chart(fig, use_container_width=True)
    t = q.groupby("Quarter")[["P50_usd", "safety_usd", "extra_95_usd"]].sum().reset_index().melt("Quarter")
    fig = px.bar(t, x="Quarter", y="value", color="variable", height=320,
                 color_discrete_map={"P50_usd": NAVY, "safety_usd": ORANGE, "extra_95_usd": "#f5c27a"})
    fig.update_layout(title="Base (P50) + safety stock (to P90) + extra for 95%", margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=-0.25), yaxis_title="USD", legend_title=None)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(q.round(0), hide_index=True, use_container_width=True)
    download(q, "procurement_plan_p90.csv")
    sku = f.groupby(["Quarter", "SKU_ID", "Region"]).agg(P50=("P50", "sum"), P90=("P90", "sum"),
                                                        P90_usd=("Revenue_P90", "sum")).reset_index().round(1)
    download(sku, "procurement_plan_by_sku.csv", "Download plan by SKU-region-quarter")
