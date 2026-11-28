import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import NAVY, ORANGE, apply, ctx, timeline


def page():
    d, sel = ctx()
    st.title("Demand explorer")
    h = apply(d["hist"], sel)
    st.caption("Drill down family → SKU → region → customer. Sidebar filters narrow the choices.")
    c = st.columns(4)
    fam = c[0].selectbox("Family", ["All"] + sorted(h.Product_Family.unique()))
    if fam != "All":
        h = h[h.Product_Family == fam]
    sku = c[1].selectbox("SKU", ["All"] + sorted(h.SKU_ID.unique()))
    if sku != "All":
        h = h[h.SKU_ID == sku]
    reg = c[2].selectbox("Region", ["All"] + sorted(h.Region.unique()))
    if reg != "All":
        h = h[h.Region == reg]
    cus = c[3].selectbox("Customer", ["All"] + sorted(h.Customer_Name.dropna().unique()))
    if cus != "All":
        h = h[h.Customer_Name == cus]
    f = d["fc"]
    f = f[f.SKU_ID.isin(h.SKU_ID.unique()) & f.Region.isin(h.Region.unique())]
    hist = h.groupby("Date")[["demand", "shipped"]].sum(min_count=1).reset_index().rename(columns={"demand": "dem", "shipped": "shp"})
    fore = f.groupby("Date")[["P10", "P50", "P90"]].sum().reset_index().rename(columns={"P10": "p10", "P50": "p50", "P90": "p90"})
    st.plotly_chart(timeline(hist, fore, "Units: history and forecast for the selection", units="Units"), use_container_width=True)

    left, right = st.columns([3, 2])
    with left:
        tm = h[h.Date >= "2025-11"].groupby(["Product_Family", "SKU_ID", "Region"]).demand.sum().reset_index()
        tm = tm[tm.demand > 0]
        if len(tm):
            fig = px.treemap(tm, path=[px.Constant("All"), "Product_Family", "SKU_ID", "Region"], values="demand",
                             color_discrete_sequence=px.colors.qualitative.Safe, height=420)
            fig.update_layout(margin=dict(l=0, r=0, t=30, b=0), title="Last 12 months demand (units)")
            st.plotly_chart(fig, use_container_width=True)
    with right:
        sea = h.groupby(["Year", "Month"]).demand.sum().unstack()
        fig = go.Figure(go.Heatmap(z=sea.to_numpy(), x=[f"{m:02d}" for m in sea.columns], y=sea.index.astype(str),
                                   colorscale="Blues", colorbar=dict(title="Units")))
        fig.update_layout(title="Seasonality (month × year)", height=420, margin=dict(l=10, r=10, t=40, b=10),
                          xaxis_title="Month", yaxis_title="Year", yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)

    a, b, c3 = st.columns(3)
    s = h.groupby(["SKU_ID", "Region"]).agg(zero=("demand", lambda x: (x == 0).mean()), n=("demand", "size"))
    with a:
        fig = px.histogram(s, x="zero", nbins=20, height=300, color_discrete_sequence=[NAVY])
        fig.update_layout(title="Share of zero months per series", xaxis_title="Share of months with 0 orders",
                          yaxis_title="Series", margin=dict(l=10, r=10, t=40, b=10), xaxis_tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
    with b:
        cy = d["cycles"].merge(s.reset_index()[["SKU_ID", "Region"]], on=["SKU_ID", "Region"])
        cc = cy.cycle_k.value_counts().sort_index().rename(lambda k: {1: "monthly", 2: "every 2nd", 3: "quarterly",
                                                                       4: "every 4th", 6: "half-yearly"}.get(k, k))
        fig = px.bar(x=cc.index.astype(str), y=cc.values, height=300, color_discrete_sequence=[ORANGE])
        fig.update_layout(title="Current ordering cycle (rule 6)", xaxis_title=None, yaxis_title="Series",
                          margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with c3:
        st.metric("Series in selection", f"{len(s):,}")
        st.metric("Months with 0 orders", f"{(h.demand == 0).mean():.1%}")
        st.metric("Gap months (unknown, not 0)", f"{h.Is_Gap.sum():,}")

    st.subheader("Lifecycle strip")
    m = d["master"].set_index("SKU_ID")
    skus = [sku] if sku != "All" else list(h.SKU_ID.unique()[:1])
    if skus:
        s0 = skus[0]
        r = m.loc[s0]
        hs = h[h.SKU_ID == s0].groupby("Date").demand.sum()
        fs = d["fc"][d["fc"].SKU_ID == s0].groupby("Date").P50.sum()
        fig = go.Figure()
        fig.add_trace(go.Bar(x=hs.index, y=hs.values, marker_color=NAVY, name="History"))
        fig.add_trace(go.Bar(x=fs.index, y=fs.values, marker_color=ORANGE, name="Forecast P50"))
        for label, dt, col in [("Launch", r.Launch_Date, "green"), ("EOL", r.EOL_Date, "red")]:
            if isinstance(dt, str) and "2019-01" <= dt <= "2028-05":
                fig.add_vline(x=dt, line_color=col, line_dash="dash")
                fig.add_annotation(x=dt, y=1, yref="paper", text=label, showarrow=False, font=dict(color=col))
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), xaxis=dict(type="category", nticks=20, categoryorder="category ascending"),
                          title=f"{s0} · {r.SKU_Description} · {r.Powertrain_Application} · {r.Lifecycle_Status}"
                                f" · launch {r.Launch_Date} · EOL {r.EOL_Date if isinstance(r.EOL_Date, str) else 'none'}"
                                f"{' · replaces ' + r.Replaces_SKU if isinstance(r.Replaces_SKU, str) else ''}",
                          yaxis_title="Units", legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig, use_container_width=True)
