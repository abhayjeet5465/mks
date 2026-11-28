"""inventory_stockouts: parse and validate the identity Lost = Req + CarriedIn - Shipped - Backordered."""
import pandas as pd

from ..io import read_raw
from .labels import map_region, norm_sku

NUM = ["Requested_Units", "Carried_In_Units", "Shipped_Units", "Backordered_Units", "Lost_Units",
       "Fill_Rate_Pct", "Stockout_Days"]


def clean_stockouts(dq):
    s = read_raw("inventory_stockouts")
    for c in NUM:
        s[c] = pd.to_numeric(s[c], errors="coerce")
    s["SKU_ID"] = norm_sku(s.SKU_ID)
    s["Region"] = map_region(s.Region)
    bad = (s.Requested_Units + s.Carried_In_Units - s.Shipped_Units - s.Backordered_Units - s.Lost_Units).abs() > 1
    dq.log("inventory_stockouts.csv", "Lost-units identity does not hold", bad.sum(), "Kept; Requested_Units used as demand",
           "", "check")
    dup = s.duplicated(["Date", "SKU_ID", "Region"])
    dq.log("inventory_stockouts.csv", "Duplicate Date-SKU-Region", dup.sum(), "Kept first", "")
    return s[~dup].reset_index(drop=True)
