import numpy as np
import pandas as pd
import streamlit as st

from common import apply, ctx, download, fmt


def page():
    d, sel = ctx()
    st.title("Planner exceptions")
    st.caption("SKU-regions that need a human look, ranked by $ at risk = (P90 − P10) × price over the 19 months.")
    f = apply(d["fc"], sel)
    h = apply(d["hist"], sel)
    l12 = h[h.Date >= "2025-11"].groupby(["SKU_ID", "Region"]).demand.sum()
    n_hist = h.groupby(["SKU_ID", "Region"]).demand.count()
    g = f.assign(risk=(f.P90 - f.P10) * f.Price).groupby(["SKU_ID", "Region"]).agg(
        family=("Product_Family", "first"), customer=("Customer_Name", "first"), P50_19m=("P50", "sum"),
        next12=("P50", lambda s: s.iloc[:12].sum()), P10=("P10", "sum"), P90=("P90", "sum"),
        risk_usd=("risk", "sum"), method=("Method", lambda s: " | ".join(sorted(set(m.split(" x ")[0] for m in s)))))
    g["last12"] = l12.reindex(g.index).fillna(0)
    g["months_history"] = n_hist.reindex(g.index).fillna(0).astype(int)
    g["change_vs_ly"] = (g.next12 - g.last12) / g.last12.replace(0, np.nan)
    g["uncertainty"] = (g.P90 - g.P10) / g.P50_19m.replace(0, np.nan)
    flags = []
    for r in g.itertuples():
        fl = []
        if abs(np.nan_to_num(r.change_vs_ly)) > 0.3:
            fl.append("big change vs last year")
        if np.nan_to_num(r.uncertainty) > 1.5:
            fl.append("high uncertainty")
        if any(k in r.method for k in ("Launch", "phase-out", "Rule 5", "Lost", "Orion", "Fallback")):
            fl.append("lifecycle/event adjustment")
        if r.months_history < 24:
            fl.append("low history")
        flags.append(", ".join(fl))
    g["why"] = flags
    ex = g[g["why"] != ""].sort_values("risk_usd", ascending=False).reset_index()
    c = st.columns(4)
    c[0].metric("Exceptions", f"{len(ex):,}")
    c[1].metric("$ at risk in exceptions", fmt(ex.risk_usd.sum(), True))
    for i, k in enumerate(["big change vs last year", "lifecycle/event adjustment"]):
        c[2 + i].metric(k.capitalize(), f"{ex.why.str.contains(k).sum():,}")
    pick = st.multiselect("Flag filter", ["big change vs last year", "high uncertainty", "lifecycle/event adjustment",
                                          "low history"])
    if pick:
        ex = ex[ex.why.apply(lambda s: all(p in s for p in pick))]
    st.dataframe(ex.style.format({"P50_19m": "{:,.0f}", "next12": "{:,.0f}", "P10": "{:,.0f}", "P90": "{:,.0f}",
                                  "risk_usd": "${:,.0f}", "last12": "{:,.0f}", "change_vs_ly": "{:+.0%}",
                                  "uncertainty": "{:.2f}"}), hide_index=True, use_container_width=True, height=560)
    download(ex, "planner_exceptions.csv")
