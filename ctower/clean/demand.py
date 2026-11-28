"""Series panel: gaps vs zeros (rule 3) and unconstrained demand (rule 7)."""
import numpy as np
import pandas as pd

from ..dq import example
from .dates import index_month, month_index

ERP = {"region": "Latin America", "start": "2023-03", "end": "2023-05"}


def build_panel(agg, dq):
    """Expand every series to a full monthly grid between its first and last observed month.
    Months with no row are gaps: demand stays NaN, never 0."""
    a = agg.copy()
    a["t"] = month_index(a.Date)
    span = a.groupby(["SKU_ID", "Region"]).t.agg(["min", "max"])
    lens = (span["max"] - span["min"] + 1).to_numpy()
    grid = pd.DataFrame({
        "SKU_ID": np.repeat(span.index.get_level_values(0), lens),
        "Region": np.repeat(span.index.get_level_values(1), lens),
        "t": np.concatenate([np.arange(a0, b0 + 1) for a0, b0 in zip(span["min"], span["max"])]),
    })
    p = grid.merge(a, on=["SKU_ID", "Region", "t"], how="left")
    p["Is_Gap"] = p.Date.isna()
    p["Date"] = index_month(p.t.to_numpy())
    p["Year"] = p.Date.str[:4].astype(int)
    p["Month"] = p.Date.str[5:7].astype(int)
    for c in ["Customer_Name", "Sales_Channel", "Product_Family"]:
        p[c] = p.groupby(["SKU_ID", "Region"])[c].transform(lambda s: s.ffill().bfill())
    p["n_lines"] = p.n_lines.fillna(0).astype(int)
    unk = ~p.Is_Gap & p.units.isna()
    erp_win = p.Region.eq(ERP["region"]) & p.Date.between(ERP["start"], ERP["end"])
    dq.log("train.csv", "Missing month inside series span (gap, not zero)", (p.Is_Gap & ~erp_win).sum(),
           "Added as Is_Gap=True, demand NaN (rule 3)", example(p, p.Is_Gap & ~erp_win, ["Date", "SKU_ID", "Region"]))
    dq.log("train.csv", "Row present but units and revenue blank", (unk & ~erp_win).sum(),
           "Treated as gap (unknown), not zero", example(p, unk & ~erp_win, ["Date", "SKU_ID", "Region"]))
    p["Is_Gap"] = p.Is_Gap | unk
    erp = p.Is_Gap & erp_win
    p["Is_ERP_Gap"] = erp
    dq.log("train.csv", "Latin America ERP migration: units not migrated (2023-03..05)", erp.sum(),
           "Kept as gap (unknown); imputed only for the model target", example(p, erp, ["Date", "SKU_ID", "Region"]),
           "event")
    return p.drop(columns="t")


def add_demand(p, stock, dq):
    """shipped = cleaned units. demand = Requested_Units in listed stockout months; the month after a
    stockout loses the back-orders carried in (they belong to the earlier month)."""
    p = p.rename(columns={"units": "shipped"})
    s = stock.rename(columns={"Date": "Date"})[["Date", "SKU_ID", "Region", "Requested_Units", "Carried_In_Units",
                                                "Shipped_Units", "Backordered_Units", "Lost_Units", "Reason",
                                                "Stockout_Days"]]
    p = p.merge(s, on=["Date", "SKU_ID", "Region"], how="left")
    p["Is_Stockout"] = p.Requested_Units.notna()
    mism = p.Is_Stockout & ~p.Is_Gap & ((p.shipped - p.Shipped_Units).abs() > np.maximum(1, 0.02 * p.Shipped_Units))
    # India-2021 units were stored /10 and rounded, so x10 is only accurate to +-5; the stockout file
    # is a third witness and wins where it exists
    dq.log("inventory_stockouts.csv", "Shipped_Units differs from cleaned train units", mism.sum(),
           "Shipped taken from inventory_stockouts (third witness)",
           example(p, mism, ["Date", "SKU_ID", "Region", "shipped", "Shipped_Units"]), "check")
    p.loc[mism, "shipped"] = p.Shipped_Units
    miss = p.Is_Stockout & p.Is_Gap
    dq.log("inventory_stockouts.csv", "Stockout month missing in train", miss.sum(),
           "Shipped and demand filled from inventory_stockouts", example(p, miss, ["Date", "SKU_ID", "Region"]))
    p.loc[miss, "shipped"] = p.Shipped_Units
    p.loc[miss, "Is_Gap"] = False
    # back-orders that arrive in the month after a listed stockout month
    g = p.groupby(["SKU_ID", "Region"])
    prev_bo = g.Backordered_Units.shift(1)
    after = ~p.Is_Stockout & prev_bo.fillna(0).gt(0)
    p["demand"] = p.shipped
    p.loc[p.Is_Stockout, "demand"] = p.Requested_Units
    p.loc[after, "demand"] = (p.shipped - prev_bo).clip(lower=0)
    p["Is_Backorder_Catchup"] = after
    dq.log("train.csv", "Stockout month: shipped below demand", p.Is_Stockout.sum(),
           "demand = Requested_Units (unconstrained)", example(p, p.Is_Stockout, ["Date", "SKU_ID", "Region"]), "event")
    dq.log("train.csv", "Month after stockout includes back-orders", after.sum(),
           "demand = shipped - carried-in back-orders", example(p, after, ["Date", "SKU_ID", "Region"]), "event")
    p["lost_units"] = p.Lost_Units.fillna(0)
    return p
