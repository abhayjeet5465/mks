"""events_calendar -> month-level table event_month(scope_type, scope_value, event_type, month)."""
import re

import pandas as pd

from ..config import FC_END
from ..io import read_raw
from .dates import month_range, parse_month


def clean_events(dq):
    e = read_raw("events_calendar")
    e["start"] = e.Start_Date.map(parse_month)
    e["end"] = e.End_Date.map(lambda s: parse_month(s) if s else None)
    day = e.Start_Date.str.len().gt(7) | e.End_Date.str.len().gt(7)
    dq.log("events_calendar.csv", "Mixed date formats (YYYY-MM and YYYY-MM-DD)", day.sum(), "Parsed to month level",
           e.loc[day, "Start_Date"].iloc[0], "format")
    open_ = e.end.isna()
    dq.log("events_calendar.csv", "Open-ended event (blank End_Date)", open_.sum(),
           "Treated as permanent from start month", e.loc[open_, "Event_ID"].iloc[0], "format")
    e["end"] = e.end.fillna(FC_END)
    pct = e.Description.str.extract(r"(\d+(?:\.\d+)?)%")[0].astype(float) / 100
    e["pct"] = pct.where(e.Event_Type.eq("Price Change"))
    rows = []
    for r in e.itertuples():
        for mth in month_range(r.start, r.end):
            rows.append((r.Event_ID, r.Scope_Type, r.Scope_Value, r.Event_Type, mth, r.pct, r.Description))
    em = pd.DataFrame(rows, columns=["Event_ID", "scope_type", "scope_value", "event_type", "month", "pct", "description"])
    return e, em


def price_rises(events):
    """Jan list-price rises: {'2027': 0.045, ...} (surcharges excluded)."""
    pr = events[events.Event_Type.eq("Price Change") & events.Description.str.contains("Annual")]
    return dict(zip(pr.start.str[:4], pr.pct))
