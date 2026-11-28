import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import GREY, NAVY, ORANGE, apply, ctx, fmt


def page():
    d, sel = ctx()
    st.title("Stockouts & lost sales")
    h = apply(d["hist"], sel)
    st_ = d["stock"].merge(h[["Date", "SKU_ID", "Region", "Product_Family", "price"]], on=["Date", "SKU_ID", "Region"])
    reg = d["register"]
    unl = reg[reg.Type.isin(["Unlisted stockout"])]
    unl = unl.merge(h[["Date", "SKU_ID", "Region"]], on=["Date", "SKU_ID", "Region"])
    c = st.columns(5)
    c[0].metric("Listed stockout months", f"{len(st_):,}")
    c[1].metric("Units lost for good", fmt(st_.Lost_Units.sum()))
    c[2].metric("Revenue lost", fmt((st_.Lost_Units * st_.price).sum(), True))
    fr = st_.Shipped_Units.sum() / (st_.Requested_Units + st_.Carried_In_Units).sum()
    c[3].metric("Fill rate in stockout months", f"{fr:.1%}")
    c[4].metric("Unlisted stockouts detected", f"{len(unl):,}")
    t = h.groupby("Date")[["shipped", "demand"]].sum().reset_index()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t.Date, y=t.demand, name="Demand (unconstrained)", line=dict(color=NAVY)))
    fig.add_trace(go.Scatter(x=t.Date, y=t.shipped, name="Shipped", line=dict(color=GREY, dash="dot")))
    gap = t.assign(g=t.demand - t.shipped)
    fig.add_trace(go.Bar(x=gap.Date, y=gap.g, name="Demand − shipped", marker_color=ORANGE, yaxis="y2", opacity=0.6))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(type="category", nticks=20, categoryorder="category ascending"),
                      yaxis=dict(title="Units"), yaxis2=dict(title="Gap (units)", overlaying="y", side="right"),
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, use_container_width=True)
    a, b = st.columns(2)
    x = st_.groupby(["Reason", "Product_Family"]).Lost_Units.sum().reset_index()
    fig = px.bar(x, x="Lost_Units", y="Reason", color="Product_Family", orientation="h", height=340)
    fig.update_layout(title="Lost units by cause and family", margin=dict(l=10, r=10, t=40, b=10), yaxis_title=None,
                      legend=dict(orientation="h", y=-0.3))
    a.plotly_chart(fig, use_container_width=True)
    y = st_.groupby(st_.Date.str[:4]).agg(req=("Requested_Units", "sum"), shp=("Shipped_Units", "sum"),
                                         lost=("Lost_Units", "sum"), bo=("Backordered_Units", "sum")).reset_index()
    fig = px.bar(y.melt("Date", ["shp", "bo", "lost"]), x="Date", y="value", color="variable", height=340,
                 color_discrete_map={"shp": NAVY, "bo": ORANGE, "lost": "#c0392b"})
    fig.update_layout(title="Stockout months per year: shipped, back-ordered, lost", margin=dict(l=10, r=10, t=40, b=10),
                      legend_title=None, xaxis_title=None, yaxis_title="Units")
    b.plotly_chart(fig, use_container_width=True)
    st.subheader("Unlisted stockouts found by the dip + catch-up detector")
    st.dataframe(unl, hide_index=True, use_container_width=True, height=300)
