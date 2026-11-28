import pandas as pd
import plotly.express as px
import streamlit as st

from common import NAVY, ORANGE, apply, ctx, series_frames, timeline

NAMES = {"final": "Final (LightGBM blend)", "gbm_p50": "LightGBM P50", "gbm_mean": "LightGBM mean",
         "cycle": "Cycle-aware naive", "snaive": "Seasonal naive", "ma12": "MA12", "tsb": "TSB", "sba": "Croston-SBA"}


def page():
    d, sel = ctx()
    st.title("Forecast & accuracy")
    hist, fore, h, f = series_frames(d, sel)
    st.plotly_chart(timeline(hist, fore, "Forecast vs history (from 2023)", start="2023-01"), use_container_width=True)

    bt = apply(d["bt_pred"], sel, {"Product_Family": "family", "Region": "region", "Sales_Channel": "channel",
                                   "Customer_Name": "customer"})
    models = ["final", "gbm_p50", "cycle", "snaive", "ma12", "tsb", "sba"]
    wape = lambda g, m: (g[f"pred_{m}"] - g.actual).abs().sum() / g.actual.sum()
    bias = lambda g, m: (g[f"pred_{m}"] - g.actual).sum() / g.actual.sum()
    st.subheader("Rolling-origin backtest (origins 2024-03, 2024-10, 2025-03; 19-month horizon)")
    st.caption("Each origin retrains on data before it. Actuals = unconstrained demand. "
               "WAPE = Σ|forecast − actual| / Σ actual. Filters apply.")
    k = pd.DataFrame([{"Model": NAMES[m], "WAPE": wape(bt, m), "Bias": bias(bt, m)} for m in models])
    cols = st.columns(len(models))
    for c, r in zip(cols, k.itertuples()):
        c.metric(r.Model, f"{r.WAPE:.1%}", f"bias {r.Bias:+.1%}", delta_color="off")

    bt = bt.assign(hb=pd.cut(bt.h, [0, 6, 12, 19], labels=["1-6", "7-12", "13-19"]).astype(str))
    long = []
    for dim in ["hb", "family", "region", "h"]:
        for key, g in bt.groupby(dim):
            for m in models:
                long.append({"dim": dim, "key": str(key), "Model": NAMES[m], "WAPE": wape(g, m), "Bias": bias(g, m)})
    L = pd.DataFrame(long)
    colors = {NAMES["final"]: ORANGE, NAMES["gbm_p50"]: "#f2b25c", NAMES["cycle"]: NAVY, NAMES["snaive"]: "#5b8db8",
              NAMES["ma12"]: "#9ab8d4", NAMES["tsb"]: "#b0b0b0", NAMES["sba"]: "#d0d0d0"}
    a, b = st.columns(2)
    x = L[L.dim == "h"].assign(key=lambda z: z.key.astype(int))
    fig = px.line(x, x="key", y="WAPE", color="Model", color_discrete_map=colors, height=360, markers=True)
    fig.update_layout(title="WAPE by horizon (months ahead)", xaxis_title="Horizon", yaxis_tickformat=".0%",
                      margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.3))
    a.plotly_chart(fig, use_container_width=True)
    x = L[L.dim == "hb"]
    fig = px.bar(x, x="key", y="WAPE", color="Model", barmode="group", color_discrete_map=colors, height=360)
    fig.update_layout(title="WAPE by horizon bucket", xaxis_title="Months ahead", yaxis_tickformat=".0%",
                      margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.3))
    b.plotly_chart(fig, use_container_width=True)
    for dim, title in [("family", "family"), ("region", "region")]:
        a, b = st.columns(2)
        x = L[(L.dim == dim) & L.Model.isin([NAMES["final"], NAMES["cycle"], NAMES["snaive"]])]
        fig = px.bar(x, y="key", x="WAPE", color="Model", barmode="group", orientation="h", color_discrete_map=colors, height=380)
        fig.update_layout(title=f"WAPE by {title}", yaxis_title=None, xaxis_tickformat=".0%",
                          margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.2))
        a.plotly_chart(fig, use_container_width=True)
        x = L[(L.dim == dim) & (L.Model == NAMES["final"])]
        fig = px.bar(x, y="key", x="Bias", orientation="h", height=380, color_discrete_sequence=[ORANGE])
        fig.update_layout(title=f"Bias of the final model by {title}", yaxis_title=None, xaxis_tickformat=".0%",
                          margin=dict(l=10, r=10, t=40, b=10))
        b.plotly_chart(fig, use_container_width=True)

    st.subheader("Prediction intervals")
    cov = d["calibration"]["coverage"]
    cal = d["calibration"]["scale_by_horizon"]
    st.dataframe(pd.DataFrame([{"Origin": k, "P10-P90 coverage raw": f"{v['raw']:.1%}",
                                "P10-P90 coverage calibrated": f"{v['calibrated']:.1%}",
                                "Pinball P10": round(v["pinball_p10"], 2), "Pinball P90": round(v["pinball_p90"], 2)}
                               for k, v in cov.items()]), hide_index=True, use_container_width=True)
    st.caption("Calibration widens P10/P90 distances per horizon bucket "
               + ", ".join(f"{k}: ×{v:.2f}" for k, v in cal.items()) + " (fitted on origin A, checked on B and C). Target 80%.")

    a, b = st.columns(2)
    with a:
        st.subheader("Experiments log")
        e = d["experiments"]
        if len(e):
            st.dataframe(e[["step", "experiment", "wape_A", "wape_B", "wape_mean", "bias_mean", "kept"]].style.format(
                {"wape_A": "{:.2%}", "wape_B": "{:.2%}", "wape_mean": "{:.2%}", "bias_mean": "{:+.2%}"}),
                hide_index=True, use_container_width=True)
            st.caption("One change at a time; kept only if mean WAPE over origins A and B improves.")
    with b:
        st.subheader("Feature importance (gain)")
        imp = d["importance"].head(20)
        fig = px.bar(imp[::-1], x="share", y="feature", orientation="h", height=520, color_discrete_sequence=[NAVY])
        fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), xaxis_tickformat=".0%", yaxis_title=None)
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("How each forecast row was produced")
    mth = f.Method.str.replace(r" x \d\.\d+ .*", " + Orion shutdown", regex=True)
    st.dataframe(f.assign(Method=mth).groupby("Method").agg(rows=("P50", "size"), units=("P50", "sum")).round(0)
                 .sort_values("rows", ascending=False).reset_index(), hide_index=True, use_container_width=True)
