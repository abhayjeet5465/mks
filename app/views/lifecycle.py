import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import NAVY, ORANGE, ctx


def page():
    d, _ = ctx()
    st.title("Lifecycle & EV shift")
    m = d["master"]
    lc = m[m.Lifecycle_Status.isin(["Planned Launch", "EOL Announced", "Discontinued"]) | m.Replaces_SKU.notna()]
    st.subheader("Launches, EOL and successors")
    st.dataframe(lc[["SKU_ID", "Product_Family", "SKU_Description", "Powertrain_Application", "Launch_Date", "EOL_Date",
                     "Replaces_SKU", "Lifecycle_Status"]], hide_index=True, use_container_width=True)

    st.subheader("Planned launches: ramp vs predecessor phase-out")
    fc, hist = d["fc"], d["hist"]
    for r in m[m.Lifecycle_Status == "Planned Launch"].itertuples():
        new = fc[fc.SKU_ID == r.SKU_ID].groupby("Date").P50.sum()
        old_f = fc[fc.SKU_ID == r.Replaces_SKU].groupby("Date").P50.sum()
        old_h = hist[(hist.SKU_ID == r.Replaces_SKU) & (hist.Date >= "2025-01")].groupby("Date").demand.sum()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=old_h.index, y=old_h.values, name=f"{r.Replaces_SKU} history", line=dict(color=NAVY)))
        fig.add_trace(go.Scatter(x=old_f.index, y=old_f.values, name=f"{r.Replaces_SKU} forecast (phase-out)",
                                 line=dict(color=NAVY, dash="dash")))
        fig.add_trace(go.Scatter(x=new.index, y=new.values, name=f"{r.SKU_ID} launch ramp", line=dict(color=ORANGE, width=3)))
        fig.add_vline(x=r.Launch_Date, line_dash="dot", line_color=ORANGE)
        eol = m.set_index("SKU_ID").EOL_Date.get(r.Replaces_SKU)
        if isinstance(eol, str):
            fig.add_vline(x=eol, line_dash="dot", line_color="red")
        fig.update_layout(title=f"{r.SKU_ID} ({r.SKU_Description}) launches {r.Launch_Date}, replaces {r.Replaces_SKU} "
                                f"(EOL {eol})", height=320, margin=dict(l=10, r=10, t=40, b=10), yaxis_title="Units",
                          xaxis=dict(type="category", nticks=16, categoryorder="category ascending"), legend=dict(orientation="h", y=-0.3))
        st.plotly_chart(fig, use_container_width=True)
    p = d["profile"]
    st.caption(f"Ramp learned from {p['n_series']} historical launch series: "
               + ", ".join(f"m{i + 1} {v:.0%}" for i, v in enumerate(p["ramp"]))
               + f". Plateau = {p['plateau_vs_pred']:.2f} × predecessor level (or {p['plateau_vs_fr']:.2f} × family-region median).")

    st.subheader("Powertrain mix: history and forecast")
    pt = m.set_index("SKU_ID").Powertrain_Application
    a = hist.assign(pt=hist.SKU_ID.map(pt), y=hist.Date.str[:4]).groupby(["y", "pt"]).demand.sum()
    b = fc.assign(pt=fc.SKU_ID.map(pt), y=fc.Date.str[:4] + " (fc)").groupby(["y", "pt"]).P50.sum()
    mix = pd.concat([a, b]).rename("units").reset_index()
    mix["y"] = mix.y.str.replace("2026 (fc)", "2026 Nov-Dec (fc)").str.replace("2028 (fc)", "2028 Jan-May (fc)")
    mix["share"] = mix.units / mix.groupby("y").units.transform("sum")
    fig = px.bar(mix, x="y", y="share", color="pt", height=360,
                 color_discrete_map={"EV": "#2e7d32", "ICE": "#8c8c8c", "Universal": NAVY})
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), yaxis_tickformat=".0%", xaxis_title=None,
                      legend_title="Powertrain", yaxis_title="Share of units")
    st.plotly_chart(fig, use_container_width=True)
