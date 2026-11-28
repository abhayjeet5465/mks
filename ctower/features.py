"""Phase D3: origin-based feature builder.

For origin o and horizon h (target month t = o + h) every feature uses only history <= o, plus inputs
that are known in advance for month t (calendar, events calendar, sku_master lifecycle, the provided
macro path). Vectorised over series with numpy, so one origin x 19 horizons takes well under a second.
"""
import numpy as np
import pandas as pd

from .anomalies import CYCLES, detect_cycle, phase_prob
from .clean.dates import month_index, month_range
from .config import FC_END, HIST_START, HORIZON

CAT_COLS = ["family", "region", "channel", "customer", "powertrain", "iclass", "cycle_k", "month"]
MACRO_KEY = "New_Vehicle_Orders_Index"


class Panel:
    """Everything the feature builder needs, as series x month arrays."""

    def __init__(self, hm, master, macro, event_month, events, keys=None):
        self.months = month_range(HIST_START, FC_END)
        self.t0 = month_index(HIST_START)
        self.T = len(self.months)
        self.T_hist = int(month_index(hm.Date.max()) - self.t0 + 1)
        self.tabs = np.arange(self.T) + self.t0
        if keys is None:
            keys = hm[["SKU_ID", "Region"]].drop_duplicates()
        keys = keys.sort_values(["SKU_ID", "Region"]).reset_index(drop=True)
        self.keys = keys
        S = self.S = len(keys)
        idx = pd.MultiIndex.from_frame(keys)
        si = idx.get_indexer(pd.MultiIndex.from_frame(hm[["SKU_ID", "Region"]]))
        ok = si >= 0
        ti = (month_index(hm.Date) - self.t0).to_numpy()
        self.Y = np.full((S, self.T), np.nan)
        self.A = np.full((S, self.T), np.nan)
        self.W = np.zeros((S, self.T))
        self.Y[si[ok], ti[ok]] = hm.y_model.to_numpy()[ok]
        self.A[si[ok], ti[ok]] = hm.demand.to_numpy()[ok]
        self.W[si[ok], ti[ok]] = hm.weight.to_numpy()[ok]
        self.active = ~np.isnan(self.Y)
        has = self.active.any(axis=1)
        self.first_t = np.where(has, self.active.argmax(axis=1), self.T_hist)

        last = hm.sort_values("Date").groupby(["SKU_ID", "Region"]).last()
        ms = master.set_index("SKU_ID")
        sku = keys.SKU_ID
        self.attr = pd.DataFrame({
            "family": sku.map(ms.Product_Family),
            "region": keys.Region,
            "channel": pd.Series(idx.map(last.Sales_Channel.to_dict()), dtype=object),
            "customer": pd.Series(idx.map(last.Customer_Name.to_dict()), dtype=object),
            "powertrain": sku.map(ms.Powertrain_Application),
        })
        # lifecycle (month indices relative to t0)
        to_t = lambda s: s.map(lambda v: month_index(v) - self.t0 if isinstance(v, str) else np.nan)
        self.launch_t = to_t(sku.map(ms.Launch_Date)).to_numpy(float)
        self.eol_t = to_t(sku.map(ms.EOL_Date)).to_numpy(float)
        succ = master.dropna(subset=["Replaces_SKU"]).set_index("Replaces_SKU").Launch_Date
        self.succ_t = to_t(sku.map(succ)).to_numpy(float)

        # family-region groups for seasonal indices
        fr = self.attr.family.astype(str) + "|" + self.attr.region
        self.g_code, self.g_names = pd.factorize(fr)

        # macro path (provided for the forecast window too)
        mc = macro.set_index("Date").reindex(self.months)
        self.macro_cols = [c for c in macro.columns if c not in ("Date", "Year", "Month")]
        self.M = mc[self.macro_cols].ffill().to_numpy(float)

        # event masks (S, T)
        self.holiday = self._mask(event_month, ["Holiday"])
        self.disrupt = self._mask(event_month, ["Disruption", "Supply Constraint", "Logistics"])
        self.custev = self._mask(event_month, ["Customer Event"])
        pr = events[events.Event_Type.eq("Price Change") & events.Description.str.contains("Annual")]
        rises = dict(zip(pr.start.str[:4].astype(int), pr.pct))
        yr = np.array([int(m[:4]) for m in self.months])
        mo = np.array([int(m[5:]) for m in self.months])
        self.month = mo
        self.rise_next = np.where(np.isin(mo, [11, 12]), [rises.get(y + 1, 0) for y in yr], 0.0)
        self.rise_now = np.where(np.isin(mo, [1, 2]), [rises.get(y, 0) for y in yr], 0.0)
        self.surcharge = np.array([("2022-07" <= m <= "2022-12") for m in self.months], float)

    def _mask(self, em, types):
        w = np.zeros((self.S, self.T), bool)
        a = self.attr
        for r in em[em.event_type.isin(types)].itertuples():
            if r.month not in self.months:
                continue
            t = self.months.index(r.month)
            if r.scope_type == "Region":
                w[(a.region == r.scope_value).to_numpy(), t] = True
            elif r.scope_type == "Product_Family":
                w[(a.family == r.scope_value).to_numpy(), t] = True
            elif r.scope_type == "Channel":
                w[(a.channel == r.scope_value).to_numpy(), t] = True
            elif r.scope_type == "Customer":
                c, g = [x.strip() for x in r.scope_value.split("|")]
                w[((a.customer == c) & (a.region == g)).to_numpy(), t] = True
            else:
                w[:, t] = True
        return w


def _nan(fn, x, axis=1):
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return fn(x, axis=axis)


def build(P, o, H=HORIZON, target=True, horizon_cap=None):
    """Feature rows for every series with history at origin index o, for h = 1..H.
    horizon_cap: drop rows whose target month index exceeds it (training / truncated backtests)."""
    sel = np.nonzero((P.first_t <= o) & P.active[:, max(0, o - 23):o + 1].any(axis=1))[0]
    Y = P.Y[sel, :o + 1]
    w12, w24 = Y[:, -12:], Y[:, -24:]
    m12 = _nan(np.nanmean, w12)
    scale = np.where(np.isfinite(m12) & (m12 > 0), m12, _nan(np.nanmean, w24))
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    nz24 = np.where(w24 > 0, w24, np.nan)
    nz12 = np.where(w12 > 0, w12, np.nan)
    cnt12 = np.sum(w12 > 0, axis=1)
    cnt24 = np.sum(w24 > 0, axis=1)
    obs24 = np.sum(~np.isnan(w24), axis=1)
    adi = np.where(cnt24 > 0, obs24 / np.maximum(cnt24, 1), 24.0)
    cv2 = (_nan(np.nanstd, nz24) / _nan(np.nanmean, nz24)) ** 2
    nzm = _nan(np.nanmean, nz12)
    nzm = np.where(np.isfinite(nzm), nzm, _nan(np.nanmean, nz24))
    ever = np.where(np.nan_to_num(Y) > 0, np.arange(Y.shape[1]), -1).max(axis=1)
    since = np.where(ever >= 0, o - ever, 99)
    iclass = np.where(adi < 1.32, np.where(np.nan_to_num(cv2) < 0.49, 0, 2), np.where(np.nan_to_num(cv2) < 0.49, 1, 3))
    order = np.where(np.isnan(w24), np.nan, (w24 > 0).astype(float))
    k, occs, cyc_acc = detect_cycle(order, P.tabs[o - order.shape[1] + 1:o + 1])
    prev12 = _nan(np.nanmean, Y[:, -24:-12]) if Y.shape[1] >= 24 else np.full(len(sel), np.nan)

    base = {
        "lvl3": _nan(np.nanmean, Y[:, -3:]) / scale, "lvl6": _nan(np.nanmean, Y[:, -6:]) / scale,
        "lvl24": _nan(np.nanmean, w24) / scale, "std12": _nan(np.nanstd, w12) / scale,
        "max12": _nan(np.nanmax, w12) / scale, "nzmean12": nzm / scale,
        "last1": Y[:, -1] / scale, "last2": Y[:, -2] / scale if Y.shape[1] > 1 else np.nan,
        "yoy_level": m12 / prev12, "nzshare12": cnt12 / np.maximum(np.sum(~np.isnan(w12), axis=1), 1),
        "adi": adi, "cv2": cv2, "since_nz": since, "iclass": iclass, "cycle_k": k, "cycle_acc": cyc_acc,
        "age": o - P.first_t[sel], "log_scale": np.log1p(scale),
        "disrupt_o": P.disrupt[sel, o].astype(float),
    }
    # seasonal indices (series and family-region) from history <= o
    mo_hist = P.month[:o + 1]
    with np.errstate(all="ignore"):
        allm = _nan(np.nanmean, Y)
        s_idx = np.stack([_nan(np.nanmean, Y[:, mo_hist == m]) for m in range(1, 13)], axis=1) / allm[:, None]
        G = P.g_code[sel]
        gs = np.zeros((G.max() + 1, o + 1))
        np.add.at(gs, G, np.nan_to_num(Y))
        g_idx = np.stack([gs[:, mo_hist == m].mean(axis=1) for m in range(1, 13)], axis=1) / gs.mean(axis=1, keepdims=True)

    rows = []
    for h in range(1, H + 1):
        t = o + h
        if horizon_cap is not None and t > horizon_cap:
            break
        mt = P.month[t]
        f = dict(base)
        f["h"] = np.full(len(sel), h)
        f["month"] = np.full(len(sel), mt)
        pp = phase_prob(k, occs, P.tabs[t])
        f["phase_prob"] = pp
        f["cycle_exp"] = pp * np.nan_to_num(nzm) / scale
        s12 = Y[:, t - 12] if t - 12 <= o else (Y[:, t - 24] if t >= 24 else np.full(len(sel), np.nan))
        f["seas_lag12"] = s12 / scale
        f["seas_lag24"] = Y[:, t - 24] / scale if 0 <= t - 24 <= o else np.nan
        f["seas_idx"] = s_idx[:, mt - 1]
        f["fr_seas_idx"] = g_idx[G, mt - 1]
        # macro: known path; change from origin at lags 1-2 (orders lead demand by ~1-2 months)
        for j, c in enumerate(P.macro_cols):
            f[f"mx_{c}"] = P.M[t - 2, j] - P.M[o, j] if c.endswith("Pct") or "PMI" in c else P.M[t - 2, j] / P.M[o, j] - 1
        jn = P.macro_cols.index(MACRO_KEY)
        f["mx_nvo_l1"] = P.M[t - 1, jn] / P.M[o, jn] - 1
        f["mx_nvo_yoy"] = P.M[t - 2, jn] / P.M[t - 14, jn] - 1
        # events
        f["rise_next"] = np.full(len(sel), P.rise_next[t])
        f["rise_now"] = np.full(len(sel), P.rise_now[t])
        f["surcharge"] = np.full(len(sel), P.surcharge[t])
        f["holiday"] = P.holiday[sel, t].astype(float)
        f["disrupt_t"] = P.disrupt[sel, t].astype(float)
        f["cust_event"] = P.custev[sel, t].astype(float)
        # lifecycle
        f["since_launch"] = t - P.launch_t[sel]
        f["to_eol"] = np.nan_to_num(P.eol_t[sel] - t, nan=99)
        f["succ_live"] = np.nan_to_num(t >= P.succ_t[sel], nan=0).astype(float)
        f["si"] = sel
        f["o"] = np.full(len(sel), o)
        f["t"] = np.full(len(sel), t)
        f["scale"] = scale
        if target:
            yt = P.Y[sel, t]
            f["y"] = yt
            f["target"] = np.clip(yt / scale, 0, 8)
            f["weight"] = P.W[sel, t] * scale
            f["actual"] = P.A[sel, t]
        rows.append(pd.DataFrame(f))
    df = pd.concat(rows, ignore_index=True)
    for c in ["family", "region", "channel", "customer", "powertrain"]:
        df[c] = P.attr[c].to_numpy()[df.si]
    return df


def build_many(P, origins, cap):
    parts = [build(P, o, horizon_cap=cap) for o in origins]
    df = pd.concat(parts, ignore_index=True)
    return df[np.isfinite(df.y)]


def to_model_frame(df, cats=None):
    meta = {"si", "o", "t", "scale", "y", "target", "weight", "actual", "hb"}
    X = df.drop(columns=[c for c in df.columns if c in meta or c.startswith("pred_")])
    for c in CAT_COLS:
        X[c] = pd.Categorical(X[c], categories=cats[c] if cats else None)
    return X


def categories(P):
    return {"family": sorted(P.attr.family.dropna().unique()), "region": sorted(P.attr.region.unique()),
            "channel": sorted(P.attr.channel.dropna().unique()), "customer": sorted(P.attr.customer.dropna().unique()),
            "powertrain": ["EV", "ICE", "Universal"], "iclass": [0, 1, 2, 3], "cycle_k": list(CYCLES),
            "month": list(range(1, 13))}
