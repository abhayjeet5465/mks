"""train.csv cleaning: raw lines -> clean lines -> one row per Date-SKU-Region."""
import pandas as pd

from ..config import HIST_END, HIST_START
from ..dq import example
from ..io import read_raw
from .dates import month_index, parse_month
from .labels import canon_customers, map_channel, map_region, norm_sku
from .numeric import reconcile

F = "train.csv"


def raw_profile(t):
    """Counts before cleaning, for the before/after panel."""
    u = pd.to_numeric(t.Units_Sold.str.replace(",", ""), errors="coerce")
    fmt = t.Date.str.replace(r"\d", "9", regex=True).str.replace(r"[A-Za-z]{3}", "Mon", regex=True)
    return {
        "rows": len(t),
        "duplicate_record_ids": int(t.Record_ID.duplicated().sum()),
        "region_labels": int(t.Region.nunique()),
        "channel_labels": int(t.Sales_Channel.nunique()),
        "customer_labels": int(t.Customer_Name.nunique()),
        "sku_labels": int(t.SKU_ID.nunique()),
        "date_formats": int(fmt.nunique()),
        "missing_region": int(t.Region.str.strip().eq("").sum()),
        "missing_family": int(t.Product_Family.eq("").sum()),
        "missing_description": int(t.SKU_Description.eq("").sum()),
        "missing_units": int(u.isna().sum()),
        "negative_units": int((u < 0).sum()),
        "units_by_year": {k: float(v) for k, v in u.abs().groupby(t.Year).sum().items()},
    }


def dedupe(t, dq):
    t = t.sort_values(["Record_ID", "Load_Timestamp"])
    dup = t.Record_ID.duplicated(keep="last")
    cols = [c for c in t.columns if c != "Load_Timestamp"]
    exact = t.duplicated(cols, keep="last") & dup
    dq.log(F, "Duplicate Record_ID, exact reload", exact.sum(), "Dropped older copy (rule 2)",
           example(t, exact, ["Record_ID"]))
    dq.log(F, "Duplicate Record_ID, changed reload", (dup & ~exact).sum(),
           "Kept row with latest Load_Timestamp (rule 2)", example(t, dup & ~exact, ["Record_ID", "Units_Sold"]))
    return t[~dup].copy()


def fix_dates(t, dq):
    parsed = t.Date.map(parse_month)
    nonstd = ~t.Date.str.match(r"^\d{4}-\d{2}$")
    dq.log(F, "Non-standard date format", nonstd.sum(), "Parsed to YYYY-MM", example(t, nonstd, ["Date"]), "format")
    bad = parsed.isna() | (parsed < HIST_START) | (parsed > HIST_END)
    ym = t.Year.str.zfill(4) + "-" + t.Month.str.zfill(2)
    load = t.Load_Timestamp.str[:7]
    gap = (month_index(load) - month_index(ym)).abs()
    ok_fallback = bad & ym.between(HIST_START, HIST_END) & (gap <= 3)
    dq.log(F, "Date out of range (e.g. 2062 typo for 2026)", bad.sum(),
           "Fell back to Year/Month when it agrees with Load_Timestamp (+-3 months)",
           example(t, bad, ["Date", "Year", "Month"]))
    parsed = parsed.where(~ok_fallback, ym)
    lost = bad & ~ok_fallback
    dq.log(F, "Unrecoverable date", lost.sum(), "Row dropped", example(t, lost, ["Record_ID", "Date"]))
    keep = ~lost
    t, parsed = t[keep].copy(), parsed[keep]
    mis = ym[keep].ne(parsed) & ~ok_fallback[keep]
    dq.log(F, "Year/Month disagree with Date", mis.sum(), "Rebuilt Year and Month from Date (rule 1)",
           example(t, mis, ["Date", "Year", "Month"]))
    t["Date"] = parsed
    t["Year"] = t.Date.str[:4]
    t["Month"] = t.Date.str[5:7].astype(int)
    return t


def fix_labels(t, master, dq):
    r = map_region(t.Region)
    blank = t.Region.str.strip().eq("")
    var = r.notna() & r.ne(t.Region)
    dq.log(F, "Region spelling variant", var.sum(), "Mapped to 6 canonical regions", example(t, var, ["Region"]), "format")
    t["Region"] = r
    c = map_channel(t.Sales_Channel)
    var = c.ne(t.Sales_Channel)
    dq.log(F, "Sales channel spelling variant", var.sum(), "Mapped to 4 canonical channels",
           example(t, var, ["Sales_Channel"]), "format")
    t["Sales_Channel"] = c
    s = norm_sku(t.SKU_ID)
    var = s.ne(t.SKU_ID)
    dq.log(F, "Malformed SKU_ID", var.sum(), "Normalised to XXX-NNN", example(t, var, ["SKU_ID"]), "format")
    unknown = ~s.isin(master.SKU_ID)
    dq.log(F, "SKU not in sku_master", unknown.sum(), "Row dropped", example(t, unknown, ["SKU_ID"]))
    t["SKU_ID"] = s
    t = t[~unknown].copy()

    cmap = canon_customers(t.Customer_Name)
    cc = t.Customer_Name.map(cmap)
    var = cc.ne(t.Customer_Name)
    n_canon = len({v for v in cmap.values() if v})
    dq.log(F, "Customer name variant (case, spacing, Inc., typos)", var.sum(),
           f"Fuzzy-matched to {n_canon} canonical names (difflib, cutoff 0.8)",
           example(t, var, ["Customer_Name"]), "format")
    t["Customer_Name"] = cc

    # product attributes come from sku_master; contradictions are logged
    mm = master.set_index("SKU_ID")
    for col in ["Product_Family", "Business_Unit", "SKU_Description"]:
        ref = t.SKU_ID.map(mm[col])
        miss = t[col].eq("")
        dq.log(F, f"Missing {col}", miss.sum(), "Filled from sku_master", example(t, miss, ["SKU_ID"]))
        contra = ~miss & t[col].ne(ref)
        dq.log(F, f"{col} contradicts sku_master", contra.sum(), "sku_master value used",
               example(t, contra, ["SKU_ID", col]))
        t[col] = ref

    # missing region: candidates are the regions where this (SKU, customer) sells; drop regions that
    # already have a row for that month (one line per Date-SKU-Region); assign when exactly one is left
    t.loc[blank, "Region"] = infer_region(t, blank)
    fill = blank & t.Region.notna()
    dq.log(F, "Missing Region", blank.sum(),
           f"Inferred for {int(fill.sum())} rows: the (SKU, customer) region whose month is still empty",
           example(t, blank, ["Record_ID", "SKU_ID", "Customer_Name"]))
    left = t.Region.isna()
    dq.log(F, "Region not inferable", left.sum(), "Row dropped", example(t, left, ["Record_ID"]))
    return t[~left].copy()


def infer_region(t, blank):
    known = t[~blank]
    have = set(zip(known.Date, known.SKU_ID, known.Region))
    cands = known.groupby(["SKU_ID", "Customer_Name"]).Region.agg(set)
    out = []
    for d, s, c in zip(t.loc[blank, "Date"], t.loc[blank, "SKU_ID"], t.loc[blank, "Customer_Name"]):
        free = [g for g in cands.get((s, c), ()) if (d, s, g) not in have]
        out.append(free[0] if len(free) == 1 else None)
    return pd.Series(out, index=t.index[blank], dtype=object)


def _join(x):
    return ",".join(sorted({v for v in x if v}))


def aggregate(lines, dq):
    """One row per Date-SKU-Region: sum units/revenue, dominant customer & channel, n_lines."""
    lines = lines.sort_values("units", ascending=False)
    g = lines.groupby(["Date", "SKU_ID", "Region"], sort=False)
    agg = g.agg(units=("units", lambda x: x.sum(min_count=1)), revenue=("revenue", "sum"), price=("price", "first"),
                Customer_Name=("Customer_Name", "first"), Sales_Channel=("Sales_Channel", "first"),
                Product_Family=("Product_Family", "first"), n_lines=("Record_ID", "size"),
                n_customers=("Customer_Name", "nunique"),
                unit_flag=("unit_flag", _join), price_flag=("price_flag", _join)).reset_index()
    multi = agg.n_lines > 1
    dq.log(F, "Several lines per Date-SKU-Region", multi.sum(), "Summed units; dominant customer/channel kept",
           example(agg, multi, ["Date", "SKU_ID", "Region", "n_lines"]))
    return agg.sort_values(["SKU_ID", "Region", "Date"]).reset_index(drop=True)


def clean_train(master, dq):
    t = read_raw("train")
    prof = raw_profile(t)
    t = dedupe(t, dq)
    t = fix_dates(t, dq)
    t = fix_labels(t, master, dq)
    t = reconcile(t, dq)
    agg = aggregate(t, dq)
    return t, agg, prof
