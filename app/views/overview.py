import pandas as pd
import plotly.express as px
import streamlit as st

from common import NAVY, ORANGE, apply, ctx, fmt, revenue_mode, series_frames, timeline


def page():
    d, sel = ctx()
    st.title("Executive overview")
    hist, fore, h, f = series_frames(d, sel)
    rev = revenue_mode()
    hist_end = h.Date.max() if len(h) else "2026-10"
    last12 = h[h.Date > f"{int(hist_end[:4]) - 1}{hist_end[4:]}"]
    next12 = f[f.Date <= "2027-10"]
    val = lambda df, c: (df[c] * df.price).sum() if rev and c in ("demand",) else df[c].sum()
    l12 = (last12.demand * last12.price).sum() if rev else last12.demand.sum()
    n12 = next12.Revenue_P50.sum() if rev else next12.P50.sum()
    c = st.columns(5)
    c[0].metric("19-month forecast (units)", fmt(f.P50.sum()))
    c[1].metric("19-month forecast (revenue)", fmt(f.Revenue_P50.sum(), True))
    c[2].metric("Next 12 vs last 12 months", fmt(n12, rev), f"{n12 / l12 - 1:+.1%}" if l12 else None)
    c[3].metric("P10 - P90 (19 months, units)", f"{fmt(f.P10.sum())} - {fmt(f.P90.sum())}")
    c[4].metric("Series forecast", f"{f.groupby(['SKU_ID', 'Region']).ngroups:,}")
    st.plotly_chart(timeline(hist, fore, "Demand: history into the forecast"), use_container_width=True)
    st.caption("Demand = unconstrained (stockout months use requested units). Shipped is shown dotted for comparison.")

    st.subheader("Mix: last 12 months vs next 12 months")
    cols = st.columns(3)
    for col, (key, label) in zip(cols, [("Product_Family", "Family"), ("Region", "Region"), ("Sales_Channel", "Channel")]):
        a = (last12.demand * (last12.price if rev else 1)).groupby(last12[key]).sum()
        b = (next12.Revenue_P50 if rev else next12.P50).groupby(next12[key]).sum()
        m = pd.DataFrame({"Last 12 months": a, "Next 12 months": b}).fillna(0).reset_index().rename(columns={key: label})
        m = m.melt(id_vars=label, var_name="Period", value_name="value")
        fig = px.bar(m, y=label, x="value", color="Period", barmode="group", orientation="h",
                     color_discrete_map={"Last 12 months": NAVY, "Next 12 months": ORANGE}, height=360)
        fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.2), title=label,
                          xaxis_title="USD" if rev else "Units", yaxis_title=None)
        col.plotly_chart(fig, use_container_width=True)

    st.subheader("Top insights")
    cards = d["insights"][:3]
    for col, card in zip(st.columns(3), cards):
        col.markdown(f"<div class='card'><h4>{card['title']}</h4><div class='small'>{card['finding']}</div>"
                     f"<p><b>Action:</b> {card['action']}</p><b>{card['impact_label']}:</b> {fmt(card['impact_usd'], True)}</div>",
                     unsafe_allow_html=True)
