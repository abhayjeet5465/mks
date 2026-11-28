"""sku_master: lifecycle dates and attributes (the reference for product labels)."""
from ..io import read_raw
from .dates import parse_month


def clean_master(dq):
    m = read_raw("sku_master")
    for c in ["Launch_Date", "EOL_Date"]:
        m[c] = m[c].map(lambda s: parse_month(s) if s else None)
    m["Replaces_SKU"] = m.Replaces_SKU.replace("", None)
    dq.log("sku_master.csv", "SKUs with planned EOL", m.EOL_Date.notna().sum(), "Forecast forced to 0 after EOL (rule 5)",
           m[m.EOL_Date.notna()].SKU_ID.iloc[0], "reference")
    dq.log("sku_master.csv", "Planned launches", (m.Lifecycle_Status == "Planned Launch").sum(),
           "Ramp from Replaces_SKU level", "", "reference")
    return m
