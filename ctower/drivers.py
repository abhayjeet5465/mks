"""Phase D1/D2: which indicator leads which family (and is the lag stable?), and the EV shift."""
import numpy as np
import pandas as pd

from .config import OUT

PERIODS = {"all": ("2020-01", "2026-10"), "2020-22": ("2020-01", "2022-12"), "2023-26": ("2023-01", "2026-10")}
LAGS = range(0, 7)


def indicator_yoy(macro, cols):
    """YoY change of each indicator: difference for %-type series, % change for indices."""
    m = macro.set_index("Date")[cols]
    out = pd.DataFrame(index=m.index)
    for c in cols:
        if c.endswith("_Pct") or c == "ISM_Manufacturing_PMI":
            out[c] = m[c] - m[c].shift(12) if c != "Auto_Production_YoY_Pct" else m[c]
        else:
            out[c] = m[c] / m[c].shift(12) - 1
    return out


def leadlag(hm, macro, cols):
    """Correlate family demand YoY (excluding MEA so the comparison is like for like) with indicator YoY
    at lags 0..6 for each period."""
    h = hm[hm.Region != "Middle East & Africa"]
    fam = h.groupby(["Date", "Product_Family"]).y_model.sum().unstack()
    fam = fam.rolling(3, min_periods=1).mean()  # smooth ordering cycles
    dy = fam / fam.shift(12) - 1
    ind = indicator_yoy(macro, cols)
    rows = []
    for f in dy.columns:
        for c in cols:
            for lag in LAGS:
                x = ind[c].shift(lag).reindex(dy.index)
                for pname, (a, b) in PERIODS.items():
                    m = (dy.index >= a) & (dy.index <= b)
                    pair = pd.concat([dy[f][m], x[m]], axis=1).dropna()
                    r = pair.iloc[:, 0].corr(pair.iloc[:, 1]) if len(pair) > 8 else np.nan
                    rows.append((f, c, lag, pname, r, len(pair)))
    ll = pd.DataFrame(rows, columns=["family", "indicator", "lag", "period", "r", "n"])
    return ll


def best_lags(ll):
    a = ll[ll.period == "all"].copy()
    a["absr"] = a.r.abs()
    best = a.loc[a.groupby(["family", "indicator"]).absr.idxmax()]
    stab = ll[ll.period != "all"].copy()
    stab["absr"] = stab.r.abs()
    sb = stab.loc[stab.groupby(["family", "indicator", "period"]).absr.idxmax()]
    sb = sb.pivot_table(index=["family", "indicator"], columns="period", values=["lag", "r"])
    sb.columns = [f"{a}_{b}" for a, b in sb.columns]
    best = best.merge(sb.reset_index(), on=["family", "indicator"])
    best["lag_stable"] = (best["lag_2020-22"] - best["lag_2023-26"]).abs() <= 1
    return best.drop(columns=["absr", "period"])


def ev_mix(hm, master):
    pt = hm.SKU_ID.map(master.set_index("SKU_ID").Powertrain_Application)
    mix = hm.assign(Powertrain=pt).groupby([hm.Date.str[:4], "Powertrain"]).y_model.sum().unstack()
    return (mix.div(mix.sum(axis=1), axis=0)).reset_index().rename(columns={"Date": "Year"})


def run(hm, macro, master, cols):
    ll = leadlag(hm, macro, cols)
    best = best_lags(ll)
    ll.to_csv(OUT / "macro_leadlag.csv", index=False)
    best.to_csv(OUT / "macro_bestlag.csv", index=False)
    ev_mix(hm, master).to_csv(OUT / "ev_mix_history.csv", index=False)
    return best
