"""Units / price / revenue reconciliation (plan step B4).

Rule 4 says a SKU has one USD price per year in every region (plus listed surcharges), so the
clean price is the *expected* price. Revenue is then used as a second witness for units: when the
recorded units and revenue/price disagree by a power of ten, the candidate closer (in log terms)
to the series' own non-zero median level wins. Nothing is deleted.
"""
import numpy as np
import pandas as pd

from ..config import INDIA_FX_ERROR_YEAR, SURCHARGE
from ..dq import example

F = "train.csv"


def _num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.strip(), errors="coerce")


def in_surcharge(date):
    return (date >= SURCHARGE["start"]) & (date <= SURCHARGE["end"])


def reference_prices(df):
    """Median recorded price per SKU-year, excluding surcharge months and zero prices."""
    ok = (df.price_raw > 0) & ~in_surcharge(df.Date)
    ref = df[ok].groupby(["SKU_ID", "Year"]).price_raw.median().rename("ref_price")
    return ref


def reconcile(df, dq):
    """df needs Date, Year (str), SKU_ID, Region, Units_Sold, Unit_Price_USD, Revenue_USD (raw str)."""
    df = df.copy()
    raw_u = df.Units_Sold.astype(str).str.strip()
    df["units_raw"] = _num(raw_u)
    df["price_raw"] = _num(df.Unit_Price_USD)
    df["rev_raw"] = _num(df.Revenue_USD)

    m = raw_u.str.contains(",")
    dq.log(F, "Units with thousands separator", m.sum(), "Removed ',' and parsed", example(df, m, ["Units_Sold"]), "format")
    m = raw_u.eq("-")
    dq.log(F, "Units written as '-'", m.sum(), "Treated as missing; recovered from revenue/price where possible",
           example(df, m, ["Record_ID", "Units_Sold"]))
    m = raw_u.eq("")
    dq.log(F, "Units blank", m.sum(), "Recovered from revenue/price where possible", example(df, m, ["Record_ID"]))
    m = df.units_raw < 0
    dq.log(F, "Negative units", m.sum(), "Sign error: absolute value taken", example(df, m, ["Record_ID", "Units_Sold"]))
    df["units_raw"] = df.units_raw.abs()
    m = df.rev_raw < 0
    dq.log(F, "Negative revenue", m.sum(), "Sign error: absolute value taken", example(df, m, ["Record_ID", "Revenue_USD"]))
    df["rev_raw"] = df.rev_raw.abs()
    m = df.rev_raw.isna()
    dq.log(F, "Revenue blank", m.sum(), "Recomputed as units x price", example(df, m, ["Record_ID"]))

    # --- price ---------------------------------------------------------------------------------
    ref = reference_prices(df)
    df = df.join(ref, on=["SKU_ID", "Year"])
    sku_med = df[df.price_raw > 0].groupby("SKU_ID").price_raw.median()
    df["ref_price"] = df.ref_price.fillna(df.SKU_ID.map(sku_med))
    df["price"] = df.ref_price * np.where(in_surcharge(df.Date), SURCHARGE["factor"], 1.0)
    ratio = df.price_raw / df.price
    cents = ratio.between(70, 140)
    fx10 = ratio.between(7, 14)
    zero = (df.price_raw == 0) & (df.units_raw > 0)
    eur = df.Region.eq("Europe") & ratio.between(0.88, 0.90)
    other = (df.price_raw > 0) & ~cents & ~fx10 & ~eur & ((ratio - 1).abs() > 0.03)
    dq.log(F, "Europe price recorded in EUR (x0.89)", eur.sum(), "Replaced by SKU-year USD reference price (rule 4)",
           example(df, eur, ["SKU_ID", "Date", "Unit_Price_USD", "price"]))
    dq.log(F, "Price recorded in cents (x100)", cents.sum(), "Replaced by SKU-year reference price",
           example(df, cents, ["SKU_ID", "Date", "Unit_Price_USD", "price"]))
    india = fx10 & df.Region.eq("India") & df.Year.eq(INDIA_FX_ERROR_YEAR)
    dq.log(F, "India 2021 price x10 (currency error)", india.sum(), "Replaced by SKU-year reference price",
           example(df, india, ["SKU_ID", "Date", "Unit_Price_USD", "price"]))
    dq.log(F, "Price x10 outside India 2021", (fx10 & ~india).sum(), "Replaced by SKU-year reference price",
           example(df, fx10 & ~india, ["SKU_ID", "Date", "Region", "Unit_Price_USD"]))
    dq.log(F, "Zero price on non-zero units", zero.sum(), "Replaced by SKU-year reference price",
           example(df, zero, ["Record_ID", "Units_Sold", "Unit_Price_USD"]))
    dq.log(F, "Price deviates >3% from SKU-year reference", other.sum(), "Replaced by SKU-year reference price (rule 4)",
           example(df, other, ["SKU_ID", "Date", "Unit_Price_USD", "price"]))
    df["price_flag"] = np.select([cents, fx10, zero, eur, other], ["cents", "x10", "zero", "eur", "deviates"], "")

    # --- units: two candidates -----------------------------------------------------------------
    # second witness: revenue / clean price. Revenue is in true USD (cents rows: r = u x true price;
    # India 2021: price x10 AND units /10, so r / true price recovers the real units).
    cand = np.round(df.rev_raw / df.price)
    u = df.units_raw
    level = df[u > 0].groupby(["SKU_ID", "Region"]).units_raw.median().rename("lvl")
    df = df.join(level, on=["SKU_ID", "Region"])
    lvl = df.lvl.fillna(df.units_raw.median())

    agree = (cand - u).abs() <= np.maximum(1, 0.02 * u)
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.log10((u / cand).to_numpy())
    pow10 = u.gt(0) & cand.gt(0) & ~agree & (np.abs(lr - np.round(lr)) < 0.06) & (np.abs(np.round(lr)) >= 1)
    with np.errstate(all="ignore"):
        use_cand = pow10 & (np.abs(np.log(cand / lvl)) < np.abs(np.log(u / lvl)))
    fill = u.isna() & cand.notna()
    k = np.round(lr)
    dq.log(F, "India 2021: units /10 alongside price x10", (use_cand & fx10).sum(),
           "Units = revenue / true price (x10); confirmed by inventory_stockouts Shipped_Units",
           example(df, use_cand & fx10, ["Record_ID", "Units_Sold", "Unit_Price_USD", "Revenue_USD"]))
    for kk, name in [(2, "Units x100 vs revenue"), (1, "Units x10 vs revenue"), (-1, "Units /10 vs revenue")]:
        mm = use_cand & (k == kk) & ~fx10
        dq.log(F, name, mm.sum(), "Units replaced by revenue/price (closer to series level)",
               example(df, mm, ["Record_ID", "Units_Sold", "Revenue_USD", "Unit_Price_USD"]))
    kept = pow10 & ~use_cand
    dq.log(F, "Revenue off by power of ten", kept.sum(), "Kept recorded units (closer to series level); revenue recomputed",
           example(df, kept, ["Record_ID", "Units_Sold", "Revenue_USD"]))
    noisy = u.gt(0) & cand.notna() & ~agree & ~pow10 & ~zero & ~eur & ~other
    dq.log(F, "Revenue does not reconcile with units x price", noisy.sum(), "Kept units, recomputed revenue",
           example(df, noisy, ["Record_ID", "Units_Sold", "Unit_Price_USD", "Revenue_USD"]))
    dq.log(F, "Units missing, recovered from revenue", fill.sum(), "units = revenue / price",
           example(df, fill, ["Record_ID", "Units_Sold", "Revenue_USD"]))
    still = u.isna() & cand.isna()
    dq.log(F, "Units and revenue both missing", still.sum(), "Left missing (treated as unknown, not zero)",
           example(df, still, ["Record_ID"]))

    df["units"] = np.where(use_cand | fill, cand, u)
    df["unit_flag"] = np.select([use_cand & fx10, use_cand & (k == 2), use_cand & (k == 1), use_cand & (k == -1), fill],
                                ["india_div10", "x100", "x10", "div10", "from_revenue"], "")
    df["revenue"] = df.units * df.price
    return df.drop(columns=["lvl"])
