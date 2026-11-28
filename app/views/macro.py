import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import NAVY, ORANGE, apply, ctx, fmt


def page():
    d, sel = ctx()
    st.title("Macro lead/lag & what-if")
    ll, best = d["leadlag"], d["bestlag"]
    ind = st.selectbox("Indicator", sorted(ll.indicator.unique()),
                       index=sorted(ll.indicator.unique()).index("New_Vehicle_Orders_Index"))
    per = st.radio("Period", ["all", "2020-22", "2023-26"], horizontal=True)
    x = ll[(ll.indicator == ind) & (ll.period == per)].pivot(index="family", columns="lag", values="r")
    fig = go.Figure(go.Heatmap(z=x.to_numpy(), x=[f"lag {c}" for c in x.columns], y=x.index, colorscale="RdBu",
                               zmid=0, zmin=-1, zmax=1, text=np.round(x.to_numpy(), 2), texttemplate="%{text}",
                               colorbar=dict(title="r")))
    fig.update_layout(title=f"Correlation of family demand YoY with {ind} YoY, by lag (months)", height=380,
                      margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Demand YoY excludes Middle East & Africa (opened 2022) so the comparison is like for like.")

    a, b = st.columns(2)
    with a:
        st.subheader("Best lag per family × indicator")
        bm = best.pivot(index="family", columns="indicator", values="lag")
        br = best.pivot(index="family", columns="indicator", values="r")
        fig = go.Figure(go.Heatmap(z=br.abs().to_numpy(), x=[c.replace("_", " ")[:18] for c in bm.columns], y=bm.index,
                                   text=bm.to_numpy().astype(int), texttemplate="%{text}", colorscale="Blues",
                                   colorbar=dict(title="|r|")))
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), xaxis_tickangle=-35)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Cell text = best lag in months; colour = strength.")
    with b:
        st.subheader("Is the lag stable?")
        s = best[best.indicator == ind][["family", "lag", "r", "lag_2020-22", "r_2020-22", "lag_2023-26", "r_2023-26",
                                         "lag_stable"]]
        st.dataframe(s.round(2), hide_index=True, use_container_width=True)
        st.caption("The lead holds during the 2020-22 shocks; in the calmer 2023-26 period it weakens and drifts.")

    st.subheader("What-if: PMI shock")
    shock = st.slider("Change in ISM Manufacturing PMI (points, sustained over the next 12 months)", -6.0, 6.0, -3.0, 0.5)
    sens = d["sens"][d["sens"].indicator == "ISM_Manufacturing_PMI"].set_index("family")
    f = apply(d["fc"], sel)
    nxt = f[f.Date <= "2027-10"]
    g = nxt.groupby("Product_Family").agg(units=("P50", "sum"), revenue=("Revenue_P50", "sum"))
    g["beta_pct_per_point"] = sens.beta.reindex(g.index).fillna(0)
    g["lag"] = sens.lag.reindex(g.index)
    g["delta_units"] = g.units * g.beta_pct_per_point * shock
    g["delta_usd"] = g.revenue * g.beta_pct_per_point * shock
    c = st.columns(3)
    c[0].metric("Next-12-month units (base)", fmt(g.units.sum()))
    c[1].metric("Units change", fmt(g.delta_units.sum()), f"{g.delta_units.sum() / g.units.sum():+.1%}")
    c[2].metric("Revenue change", fmt(g.delta_usd.sum(), True))
    fig = px.bar(g.reset_index(), x="delta_usd", y="Product_Family", orientation="h", height=320,
                 color_discrete_sequence=[ORANGE if shock > 0 else NAVY])
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Revenue change (USD)", yaxis_title=None)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Sensitivity = OLS slope of family demand YoY on PMI YoY change at the best lag (2020-2026). "
               "It is a scenario lens, not part of the forecast.")
