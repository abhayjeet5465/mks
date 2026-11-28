"""Phase C: anomaly register + modelling target.

Every flagged point gets a Type, a Category (error = fixed, event = real demand that is kept and
modelled) a Reason and an Action. The series matrix is series x months (numpy) for speed.
"""
import json

import numpy as np
import pandas as pd

from .clean.dates import month_index, month_range
from .config import HIST_END, HIST_START, OUT

CYCLES = (1, 2, 3, 4, 6)


# ---------------------------------------------------------------------------------------------------
# series matrix helpers
# ---------------------------------------------------------------------------------------------------
class Matrix:
    def __init__(self, p):
        self.months = month_range(HIST_START, HIST_END)
        self.t0 = month_index(HIST_START)
        keys = p[["SKU_ID", "Region"]].drop_duplicates().sort_values(["SKU_ID", "Region"])
        self.keys = pd.MultiIndex.from_frame(keys)
        self.si = self.keys.get_indexer(pd.MultiIndex.from_frame(p[["SKU_ID", "Region"]]))
        self.ti = (month_index(p.Date) - self.t0).to_numpy()
        self.S, self.T = len(self.keys), len(self.months)
        self.tabs = np.arange(self.T) + self.t0  # absolute month index (for phase)

    def wide(self, values, fill=np.nan):
        m = np.full((self.S, self.T), fill, dtype=float)
        m[self.si, self.ti] = np.asarray(values, dtype=float)
        return m

    def long(self, m):
        return m[self.si, self.ti]


def roll(m, w, fn, center=False, min_periods=1):
    df = pd.DataFrame(m.T).rolling(w, center=center, min_periods=min_periods)
    return getattr(df, fn)().to_numpy().T


def ffill_bfill(m):
    return pd.DataFrame(m.T).ffill().bfill().to_numpy().T


def detect_cycle(X, tabs):
    """X: (S, W) 1/0/NaN order indicator over a window, tabs: absolute month index of each column.
    For each candidate period k the occupancy of each phase residue (tabs % k) predicts the on/off
    pattern; the smallest k with the best accuracy wins. Returns k (S,), occ dict {k: (S, k)}, acc (S,)."""
    best_k = np.ones(len(X), int)
    best_acc = np.full(len(X), -1.0)
    occs = {}
    with np.errstate(all="ignore"):
        for k in CYCLES:
            res = tabs % k
            occ = np.stack([np.nanmean(X[:, res == r], axis=1) for r in range(k)], axis=1)
            occs[k] = occ
            pred = np.round(occ[:, res])
            acc = np.nanmean(np.where(np.isnan(X), np.nan, (X == pred).astype(float)), axis=1)
            acc = np.nan_to_num(acc, nan=0)
            better = acc > best_acc + 0.03  # a longer cycle must explain clearly more
            best_k = np.where(better, k, best_k)
            best_acc = np.where(better, acc, best_acc)
    return best_k, occs, best_acc


def phase_prob(k, occs, t_abs):
    """Probability of an order in absolute month t_abs given the detected cycle."""
    out = np.empty(len(k))
    for kk in CYCLES:
        m = k == kk
        if m.any():
            out[m] = occs[kk][m, t_abs % kk]
    return np.nan_to_num(out, nan=0.0)


# ---------------------------------------------------------------------------------------------------
def build(p, master, events, event_month):
    M = Matrix(p)
    D = M.wide(p.demand)                       # NaN = gap / outside span
    active = M.wide(np.ones(len(p)), 0) > 0
    nz = np.where(D > 0, D, np.nan)
    level = ffill_bfill(roll(nz, 13, "median", center=True, min_periods=3))
    level = np.where(np.isnan(level), np.nanmedian(nz, axis=1, keepdims=True), level)
    fam = p.groupby(["SKU_ID", "Region"]).Product_Family.first().reindex(M.keys).to_numpy()
    cust = p.groupby(["SKU_ID", "Region"]).Customer_Name.last().reindex(M.keys).to_numpy()
    reg = M.keys.get_level_values(1).to_numpy()
    reg_rows = []

    def add(mask, typ, cat, reason, action, value=None):
        s, t = np.nonzero(mask)
        v = (value if value is not None else D)[s, t]
        for a, b, c in zip(s, t, v):
            reg_rows.append((M.months[b], M.keys[a][0], M.keys[a][1], cust[a], c, typ, cat, reason, action))

    # event windows -------------------------------------------------------------------------------
    em = event_month[event_month.month.between(HIST_START, HIST_END)]

    def window(etype, scope_type=None, scope_values=None):
        e = em[em.event_type.eq(etype)]
        if scope_type:
            e = e[e.scope_type.eq(scope_type)]
        w = np.zeros((M.S, M.T), bool)
        for r in e.itertuples():
            t = month_index(r.month) - M.t0
            if r.scope_type == "Region":
                w[reg == r.scope_value, t] = True
            elif r.scope_type == "Product_Family":
                w[fam == r.scope_value, t] = True
            elif r.scope_type == "Customer":
                c, g = [x.strip() for x in r.scope_value.split("|")]
                w[(cust == c) & (reg == g), t] = True
            elif r.scope_type == "Channel":
                ch = p.groupby(["SKU_ID", "Region"]).Sales_Channel.last().reindex(M.keys).to_numpy()
                w[ch == r.scope_value, t] = True
            else:
                w[:, t] = True
        return w

    covid = window("Disruption")
    chip = window("Supply Constraint")
    redsea = window("Logistics")
    holiday = window("Holiday")
    strike = window("Customer Event") & (np.array([m <= "2024-12" for m in M.months])[None, :])

    order = np.where(np.isnan(D), np.nan, (D > 0).astype(float))
    expected = np.zeros_like(D)
    for t in range(M.T):
        a, b = max(0, t - 12), min(M.T, t + 12)
        kk, oc, _ = detect_cycle(order[:, a:b], M.tabs[a:b])
        expected[:, t] = level[:, t] * phase_prob(kk, oc, M.tabs[t])
    on = expected > 0.5 * level                     # an order was due this month
    with np.errstate(all="ignore"):
        ratio = np.where(on, D / expected, np.nan)  # dips/surges only judged on due months
    # C3 disruptions (real events: keep, down-weight)
    add(covid & (ratio < 0.7), "COVID disruption", "event", "Demand below 70% of local level inside a COVID lockdown window",
        "Kept; 2020 rows weight 0.3 in training")
    add(chip & (ratio < 0.7) & (D > 0), "Chip-shortage allocation", "event",
        "Electrical Assemblies demand below 70% of level during the 2021-03..2022-09 semiconductor shortage",
        "Kept; unconstrained demand from stockout file where listed")
    add(strike & (ratio < 0.6), "Customer strike / shutdown", "event",
        "Nexon Motor Group Europe labour strike (events calendar)", "Kept; measured ratio reused for Orion 2027 shutdown")

    # C2 spikes / one-off orders --------------------------------------------------------------------
    prev = pd.DataFrame(nz.T).shift(1).ffill().to_numpy().T
    nxt = pd.DataFrame(nz.T).shift(-1).bfill().to_numpy().T
    spike = (D > 3.5 * level) & ~(prev > 2 * level) & ~(nxt > 2 * level)
    add(spike, "One-off order (spike)", "event", "Isolated order > 3.5x the 13-month level with normal neighbours",
        "Kept in history; capped at 2x level in the model target")

    # C7 unlisted stockouts: dip then catch-up inside supply-constraint windows ------------------------
    listed = M.wide(p.Is_Stockout.astype(float), 0) > 0
    sup = chip | redsea
    nxt2 = np.maximum(np.nan_to_num(nxt), np.nan_to_num(pd.DataFrame(nz.T).shift(-2).bfill().to_numpy().T))
    unl = sup & ~listed & (D > 0) & (ratio < 0.6) & (nxt2 > 1.3 * level)
    add(unl, "Unlisted stockout", "event",
        "Order < 60% of level inside a supply-constraint window, followed by a > 130% catch-up; not in stockout file",
        "Demand estimated at local level; catch-up treated as back-orders")
    catch = np.zeros_like(unl)
    for s, t in zip(*np.nonzero(unl)):
        for dt in (1, 2):
            if t + dt < M.T and D[s, t + dt] > 1.3 * level[s, t + dt]:
                catch[s, t + dt] = True
                break
    add(catch & ~unl, "Back-order catch-up", "event", "Order inflated by back-orders from an unlisted stockout",
        "Model target set to local level")

    # listed stockouts (already corrected in cleaning)
    add(listed, "Listed stockout", "event", "inventory_stockouts.csv: shipped below requested",
        "Demand = Requested_Units (unconstrained)")

    # C4 early buying ----------------------------------------------------------------------------------
    nd = np.array([m[5:] in ("11", "12") for m in M.months])
    yr = np.array([int(m[:4]) for m in M.months])
    rises = {int(k): v for k, v in _price_rises(events).items()}
    big = np.array([rises.get(y + 1, 0) >= 0.05 for y in yr])
    add((nd & big)[None, :] & (ratio > 1.3) & active, "Early buying before price rise", "event",
        "Nov-Dec order > 130% of level ahead of a >= 5% January list-price rise",
        "Kept; modelled with the upcoming price-rise feature")

    # C5 holidays ---------------------------------------------------------------------------------------
    add(holiday & (ratio < 0.5), "Holiday dip", "event", "Order < 50% of level in a listed holiday month",
        "Kept; holiday flag is a model feature")

    # C6 structural breaks ------------------------------------------------------------------------------
    Dz = np.where(active, np.nan_to_num(D), np.nan)
    Dz = np.where((yr[None, :] == 2020) | covid | chip | strike | redsea, np.nan, Dz)  # disruptions are not breaks
    rev = lambda m, w, fn: getattr(pd.DataFrame(m.T)[::-1].rolling(w, min_periods=w - 2), fn)()[::-1].to_numpy().T
    mb = np.roll(roll(Dz, 12, "mean", min_periods=10), 1, axis=1)
    sb = np.roll(roll(Dz, 12, "std", min_periods=10), 1, axis=1)
    ma, sa = rev(Dz, 12, "mean"), rev(Dz, 12, "std")
    later = np.roll(rev(Dz, 8, "mean"), -6, axis=1)            # months t+6..t+13: does it stay there?
    with np.errstate(all="ignore"):
        jump = ma / mb
        z = (ma - mb) / np.sqrt(sb ** 2 / 12 + sa ** 2 / 12)
        stay = later / mb
    ok = (np.abs(z) > 3) & (((jump > 1.4) & (stay > 1.4)) | ((jump < 1 / 1.4) & (stay < 1 / 1.4)))
    jump = np.where(ok, jump, np.nan)
    jump[:, :12] = np.nan
    jump[:, -8:] = np.nan
    brk = np.zeros_like(spike)
    with np.errstate(all="ignore"):
        score = np.where(np.isnan(jump), -1, np.abs(np.log(np.where(jump > 0, jump, 1))))
    best = np.argmax(score, axis=1)
    bj = jump[np.arange(M.S), best]
    sel = np.isfinite(bj)
    brk[np.nonzero(sel)[0], best[sel]] = True
    add(brk, "Structural break (level shift)", "event",
        "12-month mean after vs before changes by > 40% (|z| > 3), still there 6-13 months later",
        "Model uses post-break level (recent-window features, pre-break rows down-weighted)", value=np.where(brk, jump, np.nan))

    # C8 ordering cycle per month (rolling 24 months) ---------------------------------------------------
    kmat = np.zeros((M.S, M.T), int)
    for t in range(23, M.T):
        k, _, _ = detect_cycle(order[:, t - 23:t + 1], M.tabs[t - 23:t + 1])
        kmat[:, t] = k
    kmat[:, :23] = kmat[:, [23]]
    stable = pd.DataFrame(kmat.T).rolling(6).apply(lambda x: x[0] if (x == x[0]).all() else np.nan, raw=True)
    stable = stable.ffill().bfill().to_numpy().T
    change = np.zeros_like(spike)
    change[:, 1:] = stable[:, 1:] != stable[:, :-1]
    add(change & active, "Ordering-cycle change", "event", "Dominant ordering period (rolling 24 months) changed and held 6 months",
        "Model uses the current cycle and phase", value=stable)

    # C9 customer switches and lost accounts -------------------------------------------------------------
    cw = p.pivot_table(index=["SKU_ID", "Region"], columns="Date", values="Customer_Name", aggfunc="first")
    cw = cw.reindex(index=M.keys, columns=M.months).ffill(axis=1)
    cv = cw.to_numpy()
    sw = np.zeros_like(spike)
    sw[:, 1:] = (cv[:, 1:] != cv[:, :-1]) & pd.notna(cv[:, 1:]) & pd.notna(cv[:, :-1])
    add(sw, "Customer switch", "event", "Customer name changes within the SKU-region series",
        "Series continued; new customer used as feature")
    eol = dict(zip(master.SKU_ID, master.EOL_Date))
    last_order = np.array([np.nonzero(r > 0)[0].max() if (r > 0).any() else 0 for r in np.nan_to_num(D)])
    k_end, _, _ = detect_cycle(order[:, -36:-12], M.tabs[-36:-12])
    lost = np.zeros_like(spike)
    lost_keys = []
    for s in range(M.S):
        e = eol.get(M.keys[s][0])
        silent = M.T - 1 - last_order[s]
        if silent >= k_end[s] + 3 and (e is None or e > M.months[last_order[s]]) and active[s, -1]:
            lost[s, last_order[s]] = True
            lost_keys.append(M.keys[s])
    add(lost, "Lost account", "event",
        "Customer stopped ordering: recorded zeros for >= cycle + 3 months up to 2026-10, SKU still active",
        "Forecast 0 (recorded zeros = no orders), flagged for planner review")

    # C10 master data vs transactions --------------------------------------------------------------------
    launch = dict(zip(master.SKU_ID, master.Launch_Date))
    mm = np.array([[M.months[t] < launch.get(M.keys[s][0], "0000") for t in range(M.T)] for s in range(M.S)])
    add(mm & (D > 0), "Sale before Launch_Date", "master-data", "Transaction precedes sku_master launch month (rule 5)",
        "Kept in history as demand; Launch_Date treated as approximate (master data issue)")

    # cleaning errors that touched values (fixed upstream) -----------------------------------------------
    uf = p.unit_flag.fillna("")
    for flag, typ in [("x100", "Units x100 (data error)"), ("x10", "Units x10 (data error)"),
                      ("div10", "Units /10 (data error)"), ("india_div10", "India 2021 units /10 + price x10")]:
        m = M.wide(uf.str.split(",").map(lambda x: flag in x).astype(float), 0) > 0
        add(m, typ, "error", "Units disagree with revenue / price by a power of ten",
            "Fixed in cleaning: revenue/price candidate closer to series level")
    gap = M.wide(p.Is_Gap.astype(float), 0) > 0
    add(gap, "Missing month (gap)", "error", "No usable row inside the series span (rule 3: not zero)",
        "Left NaN in history; imputed (level x phase) only in the model target")

    register = pd.DataFrame(reg_rows, columns=["Date", "SKU_ID", "Region", "Customer", "Value", "Type", "Category",
                                               "Reason", "Action"])

    # C11 model target ------------------------------------------------------------------------------------
    k_now, occs, _ = detect_cycle(order[:, -24:], M.tabs[-24:])
    y = np.where(np.isnan(D) & active, expected, D)
    y = np.where(spike, np.minimum(y, 2 * level), y)
    y = np.where(unl | catch, level, y)
    w = np.ones_like(y)
    w[:, yr == 2020] = 0.3
    w = np.where(np.isnan(D) & active, np.minimum(w, 0.5), w)
    w = np.where(covid | strike, 0.3, w)

    hm = p.copy()
    hm["level"] = M.long(level)
    hm["y_model"] = M.long(y)
    hm["weight"] = M.long(w)
    hm["is_spike"] = M.long(spike)
    hm["is_unlisted_stockout"] = M.long(unl | catch)
    hm["cycle_k"] = M.long(kmat)

    # event effects used by rules ---------------------------------------------------------------------------
    # strike ratio = actual / expected (level x phase from the 24 months before the strike)
    t_s = np.nonzero(strike.any(axis=0))[0]
    kk, oc, _ = detect_cycle(order[:, t_s[0] - 24:t_s[0]], M.tabs[t_s[0] - 24:t_s[0]])
    exp_ = np.stack([level[:, t_s[0] - 1] * phase_prob(kk, oc, M.tabs[t]) for t in t_s], axis=1)
    sm = strike[:, t_s]
    eff = {"strike_ratio": float(np.nansum(np.where(sm, D[:, t_s], 0)) / np.nansum(np.where(sm, exp_, 0))),
           "strike_series": int(sm.any(axis=1).sum())}
    eff.update(early_buying(hm, rises))
    eff["holiday_dip_by_region"] = holiday_dips(holiday, ratio, reg, active)
    cyc = pd.DataFrame({"SKU_ID": M.keys.get_level_values(0), "Region": reg, "cycle_k": k_now,
                        "lost_account": lost.any(axis=1), "has_break": brk.any(axis=1)})
    return register, hm, eff, cyc


def _price_rises(events):
    pr = events[events.Event_Type.eq("Price Change") & events.Description.str.contains("Annual")]
    return dict(zip(pr.start.str[:4], pr.pct))


def early_buying(hm, rises):
    """Total Nov-Dec uplift and January dip around each Jan price rise. Each year is measured against its
    own Jul-Oct base, then divided by the median of that ratio over all years (removes seasonality)."""
    tot = hm[hm.Date >= "2019-01"].groupby("Date").y_model.sum()
    rows = []
    for y, pct in rises.items():
        base = tot.reindex([f"{y - 1}-{m:02d}" for m in (7, 8, 9, 10)]).mean()
        nd = tot.reindex([f"{y - 1}-11", f"{y - 1}-12"]).mean() / base
        jan = tot.get(f"{y}-01", np.nan) / base
        if np.isfinite(nd) and np.isfinite(jan) and y - 1 != 2020:  # 2020 base is COVID-distorted
            rows.append({"year": y, "pct": pct, "nd": nd, "jan": jan})
    df = pd.DataFrame(rows)
    df["nov_dec_uplift"] = df.nd / df.nd.median() - 1
    df["jan_dip"] = df.jan / df.jan.median() - 1
    df = df.drop(columns=["nd", "jan"])
    beta_up = float(np.sum(df.pct * df.nov_dec_uplift) / np.sum(df.pct ** 2)) if len(df) else 0.0
    beta_dn = float(np.sum(df.pct * df.jan_dip) / np.sum(df.pct ** 2)) if len(df) else 0.0
    return {"early_buying": df.to_dict("records"), "uplift_per_pct": beta_up, "jan_dip_per_pct": beta_dn}


def holiday_dips(holiday, ratio, reg, active):
    out = {}
    for g in np.unique(reg):
        m = holiday & (reg == g)[:, None] & active & np.isfinite(ratio)
        o = (reg == g)[:, None] & ~holiday & active & np.isfinite(ratio) & (ratio > 0)
        if m.any():
            out[g] = float(np.nanmean(np.where(m & (ratio > 0), ratio, np.nan)) / np.nanmean(np.where(o, ratio, np.nan)) - 1)
    return out


def run(p, master, events, event_month):
    register, hm, eff, cyc = build(p, master, events, event_month)
    register.to_csv(OUT / "anomaly_register.csv", index=False)
    hm.to_parquet(OUT / "history_model.parquet", index=False)
    cyc.to_csv(OUT / "cycles.csv", index=False)
    (OUT / "event_effects.json").write_text(json.dumps(eff, indent=1))
    return register, hm, eff
