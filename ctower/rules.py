"""Phase E7: business rules applied on top of the model forecast.

Each rule writes its name into the `Method` column, so every number can be traced.
"""
import numpy as np
import pandas as pd

from .clean.dates import month_index

RAMP_MONTHS = 6


def transition_profile(hm, master):
    """Learn launch ramp and predecessor phase-out from the historical Replaces_SKU pairs.
    ramp[i]  = successor units in launch month i / its own plateau (months 6-11 after launch)
    fade[i]  = predecessor units in month i after the successor launch / its pre-launch 12-month level
    plateau_vs_pred = successor plateau / predecessor pre-launch level (same region)
    plateau_vs_fr   = successor plateau / family-region median series level (regions the predecessor never sold in)"""
    hist_end = hm.Date.max()
    D = hm.pivot_table(index=["SKU_ID", "Region"], columns="Date", values="demand", aggfunc="first")
    cols = list(D.columns)
    lvl = hm[hm.Date > f"{int(hist_end[:4]) - 1}{hist_end[4:]}"].groupby(["SKU_ID", "Region"]).demand.mean()
    fam = master.set_index("SKU_ID").Product_Family
    fr_med = lvl.groupby([lvl.index.get_level_values(0).map(fam), lvl.index.get_level_values(1)]).median()
    ramps, fades, vs_pred, vs_fr = [], [], [], []
    for r in master.dropna(subset=["Replaces_SKU"]).itertuples():
        if r.Launch_Date > hist_end or r.Launch_Date not in cols:
            continue
        L = cols.index(r.Launch_Date)
        for (sku, reg), row in D.loc[[r.SKU_ID]].iterrows():
            v = row.to_numpy(float)
            if L + 12 > len(v):
                continue
            plateau = np.nanmean(v[L + 6:L + 12])
            if not plateau > 0:
                continue
            ramps.append(v[L:L + RAMP_MONTHS] / plateau)
            if (r.Replaces_SKU, reg) in D.index:
                o = D.loc[(r.Replaces_SKU, reg)].to_numpy(float)
                pre = np.nanmean(o[max(0, L - 12):L])
                if pre > 0:
                    vs_pred.append(plateau / pre)
                    fades.append(o[L:L + RAMP_MONTHS] / pre)
            else:
                ref = fr_med.get((fam[r.SKU_ID], reg), np.nan)
                if ref > 0:
                    vs_fr.append(plateau / ref)
    ramp = np.nanmedian(np.array(ramps), axis=0)
    ramp = np.minimum.accumulate(ramp[::-1])[::-1].clip(0, 1)  # monotone non-decreasing
    fade = np.nanmedian(np.array(fades), axis=0) if fades else np.ones(RAMP_MONTHS)
    return {"ramp": [float(x) for x in ramp], "fade": [float(x) if np.isfinite(x) else 0.0 for x in fade],
            "plateau_vs_pred": float(np.nanmedian(vs_pred)), "plateau_vs_fr": float(np.nanmedian(vs_fr)),
            "n_series": len(ramps), "n_pairs_with_pred": len(vs_pred)}


def apply(fc, test, hm, master, cycles, effects, profile):
    """fc: model forecast for series with history (Date, SKU_ID, Region, p10, p50, p90).
    Returns the forecast for every test row, in test order, with a Method column."""
    out = test[["Date", "SKU_ID", "Region", "Product_Family", "Customer_Name", "Sales_Channel"]].merge(
        fc, on=["Date", "SKU_ID", "Region"], how="left")
    out["Method"] = np.where(out.p50.notna(), "LightGBM global (P50/mean blend)", "")
    ms = master.set_index("SKU_ID")
    fam = out.SKU_ID.map(ms.Product_Family)
    hist_end = hm.Date.max()
    recent = hm[hm.Date > f"{int(hist_end[:4]) - 1}{hist_end[4:]}"].groupby(["SKU_ID", "Region"]).demand.mean()
    fr_med = recent.groupby([recent.index.get_level_values(0).map(ms.Product_Family),
                             recent.index.get_level_values(1)]).median()
    ramp, fade = np.array(profile["ramp"]), np.array(profile["fade"])

    # planned launches: ramp to the predecessor's level (or the family-region median series level)
    for sku, r in ms[ms.Lifecycle_Status.eq("Planned Launch")].iterrows():
        L = month_index(r.Launch_Date)
        for reg in out.loc[out.SKU_ID.eq(sku), "Region"].unique():
            m = out.SKU_ID.eq(sku) & out.Region.eq(reg)
            pre = recent.get((r.Replaces_SKU, reg), np.nan)
            if pre > 0:
                plateau, src = pre * profile["plateau_vs_pred"], f"predecessor {r.Replaces_SKU}"
            else:
                plateau, src = fr_med.get((r.Product_Family, reg), 0) * profile["plateau_vs_fr"], "family-region median"
            i = (month_index(out.loc[m, "Date"]) - L).to_numpy()
            f = np.where(i < 0, 0, np.where(i < len(ramp), ramp[np.clip(i, 0, len(ramp) - 1)], 1.0)) * plateau
            out.loc[m, ["p10", "p50", "p90"]] = np.c_[0.5 * f, f, 1.6 * f]
            out.loc[m, "Method"] = f"Launch ramp from {src} (learned from {profile['n_series']} past launches)"
        # predecessor phase-out from the successor's launch month (cannibalisation)
        i = (month_index(out.Date) - L).to_numpy()
        pm = out.SKU_ID.eq(r.Replaces_SKU).to_numpy()
        k = np.where(i < 0, 1.0, np.where(i < len(fade), fade[np.clip(i, 0, len(fade) - 1)], 0.0))
        out.loc[pm, ["p10", "p50", "p90"]] = out.loc[pm, ["p10", "p50", "p90"]].to_numpy() * k[pm, None]
        out.loc[pm & (i >= 0), "Method"] += f" + phase-out (successor {sku})"

    # series with history the model did not cover (no activity for 24 months): last 12-month mean
    miss = out.p50.isna()
    lv = pd.Series(list(zip(out.SKU_ID, out.Region))).map(recent).to_numpy()
    out.loc[miss, ["p10", "p50", "p90"]] = np.nan_to_num(np.c_[0.5 * lv, lv, 1.6 * lv][miss.to_numpy()])
    out.loc[miss, "Method"] = "Fallback: last 12-month mean"

    # lost accounts: recorded zeros for longer than the ordering cycle allows -> 0
    lost = cycles[cycles.lost_account].set_index(["SKU_ID", "Region"]).index
    lm = pd.MultiIndex.from_frame(out[["SKU_ID", "Region"]]).isin(lost)
    out.loc[lm, ["p10", "p50"]] = 0
    out.loc[lm, "p90"] = out.loc[lm, "p90"] * 0.3
    out.loc[lm, "Method"] = "Lost account: 0 (customer stopped ordering)"

    # Orion Driveline North America retooling shutdown Jul-Aug 2027: Nexon-strike ratio
    om = out.Customer_Name.eq("Orion Driveline") & out.Region.eq("North America") & out.Date.isin(["2027-07", "2027-08"])
    out.loc[om, ["p10", "p50", "p90"]] = out.loc[om, ["p10", "p50", "p90"]].to_numpy() * effects["strike_ratio"]
    out.loc[om, "Method"] += f" x {effects['strike_ratio']:.2f} Orion shutdown (Nexon-strike template)"

    # rule 5: nothing after EOL, nothing before launch
    eol = out.SKU_ID.map(ms.EOL_Date)
    launch = out.SKU_ID.map(ms.Launch_Date)
    dead = (eol.notna() & (out.Date > eol)) | (out.Date < launch)
    out.loc[dead, ["p10", "p50", "p90"]] = 0
    out.loc[dead, "Method"] = "Rule 5: after EOL / before launch = 0"

    q = np.sort(np.nan_to_num(out[["p10", "p50", "p90"]].to_numpy(float)).clip(0), axis=1)
    out["P10"], out["P50"], out["P90"] = q[:, 0], q[:, 1], q[:, 2]
    out["Units_Sold_Forecast"] = np.round(out.P50).astype(int)
    out["family"] = fam
    return out.drop(columns=["p10", "p50", "p90"])
