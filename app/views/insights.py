import pandas as pd
import streamlit as st

from common import ctx, fmt


def page():
    d, _ = ctx()
    st.title("Insights")
    st.caption("Every number below is computed by ctower/insights.py from the pipeline outputs.")
    cards = d["insights"]
    for i in range(0, len(cards), 2):
        cols = st.columns(2)
        for col, c in zip(cols, cards[i:i + 2]):
            with col:
                st.markdown(f"<div class='card'><h4>{c['title']}</h4><div>{c['finding']}</div>"
                            f"<p style='margin-top:.5rem'><b>Recommended action:</b> {c['action']}</p>"
                            f"<b>{c['impact_label']}:</b> {fmt(c['impact_usd'], True)}</div>", unsafe_allow_html=True)
                ev = c.get("evidence", {})
                with st.expander("Evidence"):
                    if "table" in ev:
                        st.dataframe(pd.DataFrame(ev["table"]), hide_index=True, use_container_width=True)
                    for k in ("gainers", "losers"):
                        if k in ev:
                            st.write(k.title(), ev[k])
                    if "ramp" in ev:
                        st.line_chart(pd.DataFrame({"Launch ramp (share of plateau)": ev["ramp"],
                                                    "Predecessor fade": ev["fade"]}))
