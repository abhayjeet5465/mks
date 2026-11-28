"""macro_indicators cleaning: duplicated month, 2019 fractions, decimal shifts, gaps."""
import numpy as np
import pandas as pd

from ..dq import example
from ..io import read_raw

F = "macro_indicators.csv"


def clean_macro(dq):
    m = read_raw("macro_indicators")
    cols = [c for c in m.columns if c not in ("Date", "Year", "Month")]
    dup = m.Date.duplicated(keep="last")
    dq.log(F, "Duplicated month", dup.sum(), "Kept the last row", example(m, dup, ["Date"]))
    m = m[~dup].reset_index(drop=True)
    for c in cols:
        m[c] = pd.to_numeric(m[c], errors="coerce")
    blanks = m[cols].isna()
    for c in cols:
        dq.log(F, f"Missing value: {c}", blanks[c].sum(), "Linear interpolation", example(m, blanks[c], ["Date"]))

    # Auto production YoY stored as a fraction in 2019 (|x| < 1 while the rest is in percent)
    ap = "Auto_Production_YoY_Pct"
    frac = m.Date.str.startswith("2019") & (m[ap].abs() < 1)
    dq.log(F, "Auto_Production_YoY_Pct stored as fraction (2019)", frac.sum(), "Multiplied by 100",
           example(m, frac, ["Date", ap]))
    m.loc[frac, ap] *= 100

    # decimal shifts: >= 5x off a rolling median (level series only; YoY can cross zero)
    for c in cols:
        if c == ap:
            continue
        med = m[c].rolling(7, center=True, min_periods=3).median()
        bad = (m[c] / med > 5) | (m[c] / med < 0.2)
        dq.log(F, f"Decimal-shift outlier: {c}", bad.sum(), "Set to NaN and interpolated", example(m, bad, ["Date", c]))
        m.loc[bad, c] = np.nan
    m[cols] = m[cols].interpolate(limit_direction="both")
    m["Year"] = m.Date.str[:4].astype(int)
    m["Month"] = m.Date.str[5:7].astype(int)
    return m, cols
