import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import BAND, GREY, NAVY, ORANGE, apply, ctx, timeline

CYC = {1: "every month", 2: "every second month", 3: "quarterly", 4: "every fourth month", 6: "twice a year"}
FEAT = {"seas_lag12": "same month last year", "phase_prob": "ordering-cycle phase", "seas_idx": "series seasonality",
        "cycle_exp": "order size x cycle", "std12": "recent volatility", "seas_lag24": "same month 2 years ago",
        "log_scale": "series size", "max12": "recent peak", "lvl3": "last 3 months level", "lvl6": "last 6 months level",
        "yoy_level": "year-on-year trend", "rise_next": "upcoming price rise", "rise_now": "price rise this month",
        "holiday": "holiday month", "since_nz": "months since last order", "fr_seas_idx": "family-region seasonality",
        "nzmean12": "average order size", "h": "months ahead", "month": "calendar month"}


def page():
    d, sel = ctx()
    st.title("Forecast explainer")
    st.caption("Pick one SKU-region: its history, forecast and band, the method and rules applied, the top drivers "
               "(LightGBM contributions), its ordering cycle and anomalies, and a plain-English explanation.")
    f = apply(d["fc"], sel)
    keys = f.groupby(["SKU_ID", "Region"]).P50.sum().sort_values(ascending=False)
    if not len(keys):
        st.info("No forecast rows for the current filters.")
        return
    k = st.selectbox("SKU | Region (largest first)", [f"{a} | {b}" for a, b in keys.index])
    s, g = k.split(" | ")
    x = d["fc"][(d["fc"].SKU_ID == s) & (d["fc"].Region == g)].sort_values("Date")
    h = d["hist"][(d["hist"].SKU_ID == s) & (d["hist"].Region == g)]
    hist = h[["Date", "demand", "shipped"]].rename(columns={"demand": "dem", "shipped": "shp"})
    fore = x[["Date", "P10", "P50", "P90"]].rename(columns={"P10": "p10", "P50": "p50", "P90": "p90"})
    st.plotly_chart(timeline(hist, fore, f"{s} in {g}", units="Units"), use_container_width=True)

    m = d["master"].set_index("SKU_ID").loc[s]
    cy = d["cycles"][(d["cycles"].SKU_ID == s) & (d["cycles"].Region == g)]
    k_now = int(cy.cycle_k.iloc[0]) if len(cy) else None
    reg = d["register"][(d["register"].SKU_ID == s) & (d["register"].Region == g)]
    a, b, c = st.columns(3)
    a.metric("19-month forecast (P50)", f"{x.P50.sum():,.0f} units")
    b.metric("Last 12 months demand", f"{h[h.Date >= '2025-11'].demand.sum():,.0f} units")
    c.metric("Ordering cycle", CYC.get(k_now, "new series") if k_now else "new series")

    methods = x.Method.unique()
    st.markdown("**Method and rules applied:** " + " · ".join(methods))
    drv = [c for c in x.columns if c.startswith("driver") and not c.endswith("_units")]
    if drv and x.driver1.notna().any():
        rows = []
        for _, r in x.iterrows():
            for j in range(1, 6):
                if isinstance(r.get(f"driver{j}"), str):
                    rows.append((r[f"driver{j}"], r[f"driver{j}_units"]))
        dd = pd.DataFrame(rows, columns=["feature", "units"]).groupby("feature").units.sum()
        dd = dd.reindex(dd.abs().sort_values(ascending=False).index).head(8)
        fig = go.Figure(go.Bar(x=dd.values, y=[FEAT.get(i, i) for i in dd.index], orientation="h",
                               marker_color=[ORANGE if v > 0 else NAVY for v in dd.values]))
        fig.update_layout(title="Top drivers over the 19 months (units added / removed vs the model's base)", height=330,
                          margin=dict(l=10, r=10, t=40, b=10), yaxis=dict(autorange="reversed"), xaxis_title="Units")
        st.plotly_chart(fig, use_container_width=True)
        top = dd.index[0]
    else:
        top = None

    st.subheader("In plain English")
    last12 = h[h.Date >= "2025-11"].demand.sum()
    nxt12 = x[x.Date <= "2027-10"].P50.sum()
    txt = [f"**{s}** ({m.SKU_Description}, {m.Powertrain_Application}) sells in **{g}** to "
           f"**{x.Customer_Name.iloc[0]}** via {x.Sales_Channel.iloc[0]}."]
    if k_now:
        txt.append(f"The customer orders **{CYC[k_now]}**, so the forecast puts orders in those months.")
    if last12 > 0:
        txt.append(f"The next 12 months forecast is **{nxt12:,.0f} units**, {nxt12 / last12 - 1:+.0%} vs the last 12 months "
                   f"({last12:,.0f}).")
    if top:
        txt.append(f"The biggest single driver is **{FEAT.get(top, top)}**.")
    for mm in methods:
        if "Orion" in mm:
            txt.append(f"Jul-Aug 2027 is cut to {d['effects']['strike_ratio']:.0%} for the Orion retooling shutdown, "
                       "using the ratio measured in the 2023 Nexon strike.")
        if "Launch" in mm:
            txt.append("This is a new launch: it ramps along the curve learned from past launches.")
        if "phase-out" in mm:
            txt.append("A successor launches in the window, so this SKU phases out along the learned fade curve.")
        if "Rule 5" in mm:
            txt.append(f"After EOL ({m.EOL_Date}) the forecast is exactly 0 (rule 5).")
        if "Lost account" in mm:
            txt.append("The customer stopped ordering (recorded zeros), so the forecast is 0 and flagged for review.")
    if len(reg):
        txt.append(f"History has **{len(reg)} flagged points** ({', '.join(reg.Type.value_counts().index[:3])}); "
                   "errors were fixed and real events kept, with spikes capped for training.")
    st.markdown(" ".join(txt))
    a, b = st.columns(2)
    a.dataframe(x[["Date", "P10", "P50", "P90", "Units_Sold_Forecast", "Method"]].round(1), hide_index=True,
                use_container_width=True, height=300)
    b.dataframe(reg, hide_index=True, use_container_width=True, height=300)
