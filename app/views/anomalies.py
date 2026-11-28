import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import GREY, NAVY, ORANGE, apply, ctx, download


def page():
    d, sel = ctx()
    st.title("Anomaly monitor")
    h = apply(d["hist"], sel)
    keys = h[["SKU_ID", "Region"]].drop_duplicates()
    reg = d["register"].merge(keys, on=["SKU_ID", "Region"])  # family/channel/customer filters act via the series
    cat = st.radio("Category", ["All", "event (real, kept and modelled)", "error (fixed)",
                                "master-data (reference contradicts transactions)"], horizontal=True)
    if cat != "All":
        reg = reg[reg.Category == cat.split(" ")[0]]
    types = sorted(reg.Type.unique())
    pick = st.multiselect("Anomaly types", types, default=[t for t in types if t not in ("Listed stockout", "Missing month (gap)")])
    r = reg[reg.Type.isin(pick)]

    c = st.columns(4)
    c[0].metric("Flagged points", f"{len(r):,}")
    c[1].metric("Types", r.Type.nunique())
    c[2].metric("Real events", f"{(r.Category == 'event').sum():,}")
    c[3].metric("Errors fixed / master-data", f"{(r.Category == 'error').sum():,} / {(r.Category == 'master-data').sum():,}")

    tot = h.groupby("Date").demand.sum().reset_index()
    cnt = r.groupby(["Date", "Type"]).size().reset_index(name="count")
    cnt = cnt.merge(tot, on="Date", how="left")
    fig = go.Figure(go.Scatter(x=tot.Date, y=tot.demand, name="Demand", line=dict(color=NAVY)))
    pal = px.colors.qualitative.Bold
    for i, (t, g) in enumerate(cnt.groupby("Type")):
        fig.add_trace(go.Scatter(x=g.Date, y=g.demand, mode="markers", name=t,
                                 marker=dict(size=6 + 18 * (g["count"] / cnt["count"].max()) ** 0.5, color=pal[i % len(pal)],
                                             line=dict(width=1, color="white")),
                                 customdata=g["count"], hovertemplate="%{x}: %{customdata} flagged<extra>" + t + "</extra>"))
    fig.update_layout(title="Flagged points on the demand series (marker size = count)", height=420,
                      margin=dict(l=10, r=10, t=40, b=10), xaxis=dict(type="category", nticks=20, categoryorder="category ascending"), yaxis_title="Units",
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Inspector: one SKU-region")
    keys = r.groupby(["SKU_ID", "Region"]).size().sort_values(ascending=False)
    if len(keys):
        opts = [f"{a} | {b}" for a, b in keys.index[:300]]
        k = st.selectbox("Series (most flagged first)", opts)
        s, g = k.split(" | ")
        x = d["hist"][(d["hist"].SKU_ID == s) & (d["hist"].Region == g)]
        rr = reg[(reg.SKU_ID == s) & (reg.Region == g)]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x.Date, y=x.shipped, name="Shipped", line=dict(color=GREY, dash="dot")))
        fig.add_trace(go.Scatter(x=x.Date, y=x.demand, name="Demand (unconstrained)", line=dict(color=NAVY)))
        fig.add_trace(go.Scatter(x=x.Date, y=x.y_model, name="Model target", line=dict(color=ORANGE, dash="dash")))
        mk = rr.merge(x[["Date", "demand"]], on="Date")
        for i, (t, gg) in enumerate(mk.groupby("Type")):
            fig.add_trace(go.Scatter(x=gg.Date, y=gg.demand.fillna(0), mode="markers", name=t,
                                     marker=dict(size=11, symbol="diamond", color=pal[i % len(pal)])))
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(type="category", nticks=20, categoryorder="category ascending"),
                          yaxis_title="Units", legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(rr, hide_index=True, use_container_width=True)

    st.subheader("Anomaly register")
    st.dataframe(r.groupby(["Type", "Category", "Reason", "Action"]).size().rename("points").reset_index()
                 .sort_values("points", ascending=False), hide_index=True, use_container_width=True)
    st.dataframe(r.head(5000), hide_index=True, use_container_width=True, height=320)
    download(r, "anomaly_register_filtered.csv")
