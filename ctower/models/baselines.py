"""Baselines, computed per series at an origin and broadcast to every horizon.
Y is (series, months up to the origin) with NaN for gaps."""
import numpy as np


def croston_sba(Y, alpha=0.1):
    """Croston with the Syntetos-Boylan correction: (1 - a/2) * size / interval."""
    S = len(Y)
    z = np.full(S, np.nan)
    p = np.full(S, np.nan)
    q = np.ones(S)
    for t in range(Y.shape[1]):
        y = Y[:, t]
        known = ~np.isnan(y)
        d = known & (y > 0)
        first = d & np.isnan(z)
        z = np.where(first, y, np.where(d, z + alpha * (y - z), z))
        p = np.where(first, q, np.where(d, p + alpha * (q - p), p))
        q = np.where(d, 1, q + known)
    return np.nan_to_num((1 - alpha / 2) * z / p)


def tsb(Y, alpha=0.1, beta=0.1):
    """Teunter-Syntetos-Babai: smooths the order probability every period, so it decays for dead series."""
    S = len(Y)
    z = np.full(S, np.nan)
    pr = np.full(S, np.nan)
    for t in range(Y.shape[1]):
        y = Y[:, t]
        known = ~np.isnan(y)
        d = known & (y > 0)
        z = np.where(np.isnan(z) & d, y, np.where(d, z + alpha * (y - z), z))
        pr = np.where(np.isnan(pr) & known, d.astype(float), np.where(known, pr + beta * (d - pr), pr))
    return np.nan_to_num(pr * z)


def add_baselines(df, P):
    """Adds pred_snaive, pred_ma12, pred_tsb, pred_sba, pred_cycle columns (units) to a feature frame."""
    df = df.copy()
    ma12 = np.nan_to_num(df.scale.to_numpy())
    df["pred_ma12"] = ma12
    sn = (df.seas_lag12 * df.scale).to_numpy()
    df["pred_snaive"] = np.where(np.isnan(sn), ma12, sn)
    df["pred_cycle"] = (df.cycle_exp * df.scale).to_numpy()
    df["pred_tsb"] = 0.0
    df["pred_sba"] = 0.0
    for o, g in df.groupby("o").groups.items():
        sel = np.unique(df.loc[g, "si"].to_numpy())
        Y = P.Y[sel, :o + 1]
        pos = np.searchsorted(sel, df.loc[g, "si"].to_numpy())
        df.loc[g, "pred_tsb"] = tsb(Y)[pos]
        df.loc[g, "pred_sba"] = croston_sba(Y)[pos]
    return df
