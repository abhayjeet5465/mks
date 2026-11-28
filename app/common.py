"""Shared loaders, filters and charts. The app reads only outputs/ (never data/)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

OUT = Path(__file__).resolve().parents[1] / "outputs"
NAVY, ORANGE, BAND = "#1f4e79", "#e07b00", "rgba(224,123,0,0.18)"
GREY, RED, GREEN = "#8c8c8c", "#c0392b", "#2e7d32"
FC_START = "2026-11"


@st.cache_data(show_spinner=False)
def load():
    d = {}
    hm = pd.read_parquet(OUT / "history_model.parquet")
    hm["price"] = hm.groupby(["SKU_ID", "Year"]).price.transform(lambda s: s.fillna(s.median()))
    hm["price"] = hm.groupby("SKU_ID").price.transform(lambda s: s.ffill().bfill())
    d["hist"] = hm
    d["fc"] = pd.read_parquet(OUT / "forecast.parquet")
    d["master"] = pd.read_csv(OUT / "sku_master_clean.csv")
    d["dq"] = pd.read_csv(OUT / "dq_report.csv")
    d["raw_profile"] = json.loads((OUT / "raw_profile.json").read_text())
    d["register"] = pd.read_csv(OUT / "anomaly_register.csv")
    d["bt_metrics"] = pd.read_csv(OUT / "backtest_metrics.csv")
    d["bt_pred"] = pd.read_parquet(OUT / "backtest_predictions.parquet")
    d["experiments"] = pd.read_csv(OUT / "experiments.csv") if (OUT / "experiments.csv").exists() else pd.DataFrame()
    d["importance"] = pd.read_csv(OUT / "feature_importance.csv")
    d["insights"] = json.loads((OUT / "insights.json").read_text())
    d["leadlag"] = pd.read_csv(OUT / "macro_leadlag.csv")
    d["bestlag"] = pd.read_csv(OUT / "macro_bestlag.csv")
    d["sens"] = pd.read_csv(OUT / "whatif_sensitivity.csv")
    d["stock"] = pd.read_csv(OUT / "stockouts_clean.csv")
    d["cycles"] = pd.read_csv(OUT / "cycles.csv")
    d["effects"] = json.loads((OUT / "event_effects.json").read_text())
    d["calibration"] = json.loads((OUT / "calibration.json").read_text())
    d["profile"] = json.loads((OUT / "transition_profile.json").read_text())
    d["macro"] = pd.read_csv(OUT / "macro_clean.csv")
    d["ev_mix"] = pd.read_csv(OUT / "ev_mix_history.csv")
    return d


FILTERS = [("Product_Family", "Family"), ("SKU_ID", "SKU"), ("Region", "Region"),
           ("Sales_Channel", "Channel"), ("Customer_Name", "Customer")]


def sidebar_filters(d):
    st.sidebar.markdown("### Filters")
    st.sidebar.caption("Apply to every view")
    h = d["hist"]
    sel = {}
    scope = h
    for col, label in FILTERS:
        opts = sorted(scope[col].dropna().unique())
        if col == "SKU_ID":
            opts = sorted(set(opts) | set(d["fc"].loc[d["fc"].Product_Family.isin(sel.get("Product_Family") or d["fc"].Product_Family), "SKU_ID"]))
        prev = [v for v in st.session_state.get(f"f_{col}", []) if v in opts]
        sel[col] = st.sidebar.multiselect(label, opts, default=prev, key=f"f_{col}", placeholder="All")
        if sel[col]:
            scope = scope[scope[col].isin(sel[col])]
    st.session_state["measure"] = st.sidebar.radio("Measure", ["Units", "Revenue (USD)"], horizontal=True,
                                                   key="measure_radio")
    if st.sidebar.button("Clear filters"):
        for col, _ in FILTERS:
            st.session_state[f"f_{col}"] = []
        st.rerun()
    return sel


def apply(df, sel, colmap=None):
    colmap = colmap or {}
    for col, vals in sel.items():
        c = colmap.get(col, col)
        if vals and c in df.columns:
            df = df[df[c].isin(vals)]
    return df


def ctx():
    d = load()
    sel = st.session_state.get("sel", {})
    return d, sel


def revenue_mode():
    return st.session_state.get("measure", "Units").startswith("Revenue")


def fmt(x, money=False):
    if x is None or not np.isfinite(x):
        return "-"
    s = "$" if money else ""
    a = abs(x)
    if a >= 1e9:
        return f"{s}{x / 1e9:,.2f}B"
    if a >= 1e6:
        return f"{s}{x / 1e6:,.2f}M"
    if a >= 1e4:
        return f"{s}{x / 1e3:,.1f}K"
    return f"{s}{x:,.0f}"


def series_frames(d, sel):
    """Monthly totals for the selection: history (demand, shipped) and forecast (P10/P50/P90)."""
    h = apply(d["hist"], sel)
    f = apply(d["fc"], sel)
    rev = revenue_mode()
    hh = h.assign(dem=h.demand * (h.price if rev else 1), shp=h.shipped * (h.price if rev else 1))
    hist = hh.groupby("Date")[["dem", "shp"]].sum(min_count=1).reset_index()
    if rev:
        fq = f.assign(p10=f.Revenue_P10, p50=f.Revenue_P50, p90=f.Revenue_P90)
    else:
        fq = f.assign(p10=f.P10, p50=f.P50, p90=f.P90)
    fore = fq.groupby("Date")[["p10", "p50", "p90"]].sum().reset_index()
    return hist, fore, h, f


def timeline(hist, fore, title="", start=None, show_shipped=True, height=380, units=None):
    """One continuous timeline: history (navy) -> forecast P50 (orange) with the P10-P90 band, shaded window."""
    if start:
        hist = hist[hist.Date >= start]
    hist = hist.sort_values("Date").assign(Date=lambda x: pd.to_datetime(x.Date))
    fore = fore.sort_values("Date").assign(Date=lambda x: pd.to_datetime(x.Date))
    fig = go.Figure()
    if len(fore):
        x_band = list(fore.Date) + list(fore.Date[::-1])
        fig.add_trace(go.Scatter(x=x_band, y=list(fore.p90) + list(fore.p10[::-1]), fill="toself", fillcolor=BAND,
                                 line=dict(width=0), name="P10-P90", hoverinfo="skip"))
    if show_shipped and "shp" in hist:
        fig.add_trace(go.Scatter(x=hist.Date, y=hist.shp, name="Shipped", line=dict(color=GREY, width=1, dash="dot")))
    fig.add_trace(go.Scatter(x=hist.Date, y=hist.dem, name="Demand (history)", line=dict(color=NAVY, width=2)))
    if len(fore) and len(hist):
        bridge = pd.concat([hist.tail(1).rename(columns={"dem": "p50"})[["Date", "p50"]], fore[["Date", "p50"]]])
        fig.add_trace(go.Scatter(x=bridge.Date, y=bridge.p50, name="Forecast P50", line=dict(color=ORANGE, width=2.5)))
    if len(fore):
        fig.add_vrect(x0=pd.Timestamp(FC_START) - pd.Timedelta(days=15), x1=fore.Date.max() + pd.Timedelta(days=15), fillcolor="rgba(224,123,0,0.06)", line_width=0,
                      annotation_text="FORECAST", annotation_position="top left",
                      annotation_font=dict(color=ORANGE, size=12))
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=40 if title else 10, b=10),
                      legend=dict(orientation="h", y=-0.15), hovermode="x unified",
                      yaxis_title=units or ("USD" if revenue_mode() else "Units"), xaxis=dict(type="date", tickformat="%Y-%m"))
    return fig


def bar(df, x, y, title="", color=NAVY, height=320, orientation="v", **kw):
    fig = go.Figure(go.Bar(x=df[x] if orientation == "v" else df[y], y=df[y] if orientation == "v" else df[x],
                           marker_color=color, orientation=orientation, **kw))
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=40 if title else 10, b=10))
    return fig


def download(df, name, label=None):
    st.download_button(label or f"Download {name}", df.to_csv(index=False).encode(), file_name=name, mime="text/csv")
