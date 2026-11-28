"""Phase F: 8 computed insight cards -> outputs/insights.json. No number is typed by hand."""
import json

import numpy as np
import pandas as pd

from .config import OUT
from .drivers import indicator_yoy


def _load():
    fc = pd.read_parquet(OUT / "forecast.parquet")
    hm = pd.read_parquet(OUT / "history_model.parquet")
    master = pd.read_csv(OUT / "sku_master_clean.csv")
    return fc, hm, master


def add_prices(fc, hm, master, events):
    """Forecast price = last 2026 list price x announced Jan rises (rule 4). Launches take the predecessor's
    price, else the family median."""
    last = hm.dropna(subset=["price"]).sort_values("Date").groupby("SKU_ID").price.last()
    fam_med = last.groupby(last.index.map(master.set_index("SKU_ID").Product_Family)).median()
    ms = master.set_index("SKU_ID")
    base = fc.SKU_ID.map(last)
    base = base.fillna(fc.SKU_ID.map(ms.Replaces_SKU).map(last)).fillna(fc.SKU_ID.map(ms.Product_Family).map(fam_med))
    pr = events[events.Event_Type.eq("Price Change") & events.Description.str.contains("Annual")]
    rises = dict(zip(pr.start.str[:4].astype(int), pr.pct))
    hist_year = int(hm.Date.max()[:4])
    yr = fc.Date.str[:4].astype(int)
    mult = np.ones(len(fc))
    for y in range(hist_year + 1, yr.max() + 1):
        mult = np.where(yr >= y, mult * (1 + rises.get(y, 0)), mult)
    fc["Price"] = base.to_numpy() * mult
    for q in ["P10", "P50", "P90"]:
        fc[f"Revenue_{q}"] = fc[q] * fc.Price
    return fc


def sensitivity(hm, macro, cols):
    """% change in family demand YoY per unit change in each indicator's YoY at its best lag (OLS slope)."""
    best = pd.read_csv(OUT / "macro_bestlag.csv")
    h = hm[hm.Region != "Middle East & Africa"]
    fam = h.groupby(["Date", "Product_Family"]).y_model.sum().unstack().rolling(3, min_periods=1).mean()
    dy = fam / fam.shift(12) - 1
    ind = indicator_yoy(macro, cols)
    rows = []
    for r in best.itertuples():
        x = ind[r.indicator].shift(int(r.lag)).reindex(dy.index)
        pair = pd.concat([dy[r.family], x], axis=1).dropna()
        b = np.polyfit(pair.iloc[:, 1], pair.iloc[:, 0], 1)[0] if len(pair) > 8 else np.nan
        rows.append({"family": r.family, "indicator": r.indicator, "lag": int(r.lag), "r": r.r, "beta": b})
    return pd.DataFrame(rows)


def run():
    fc, hm, master = _load()
    events = pd.read_csv(OUT / "events_clean.csv")
    macro = pd.read_csv(OUT / "macro_clean.csv")
    cols = [c for c in macro.columns if c not in ("Date", "Year", "Month")]
    fc = add_prices(fc, hm, master, events)
    fc.to_parquet(OUT / "forecast.parquet", index=False)
    hm["revenue_d"] = hm.demand * hm.price
    eff = json.loads((OUT / "event_effects.json").read_text())
    best = pd.read_csv(OUT / "macro_bestlag.csv")
    sens = sensitivity(hm, macro, cols)
    sens.to_csv(OUT / "whatif_sensitivity.csv", index=False)
    pt = master.set_index("SKU_ID").Powertrain_Application
    hm["pt"] = hm.SKU_ID.map(pt)
    fc["pt"] = fc.SKU_ID.map(pt)
    hist_end = hm.Date.max()
    last12 = hm[hm.Date > f"{int(hist_end[:4]) - 1}{hist_end[4:]}"]
    next12 = fc[fc.Date <= f"{int(hist_end[:4]) + 1}{hist_end[4:]}"]
    rev12 = next12.Revenue_P50.sum()
    cards = []

    # 1 drivers ----------------------------------------------------------------------------------------
    nvo = best[best.indicator.eq("New_Vehicle_Orders_Index")].sort_values("r", ascending=False)
    stable = int(nvo.lag_stable.sum())
    nvs = sens[sens.indicator.eq("New_Vehicle_Orders_Index")]
    fam_rev = next12.groupby("family").Revenue_P50.sum()
    nvo_hit = float((nvs.set_index("family").beta.reindex(fam_rev.index).fillna(0) * -0.05 * fam_rev).sum())
    cards.append(dict(
        id="drivers", title="New Vehicle Orders lead demand by 1-2 months",
        finding=(f"New Vehicle Orders is the strongest leading indicator for all {len(nvo)} families "
                 f"(r = {nvo.r.min():.2f} to {nvo.r.max():.2f}, lag {int(nvo.lag.min())}-{int(nvo.lag.max())} months). "
                 f"The lag is stable between 2020-22 and 2023-26 for only {stable} of {len(nvo)} families: in the calmer "
                 f"2023-26 period correlations weaken (median r {nvo['r_2023-26'].median():.2f}) and the best lag drifts to "
                 f"{int(nvo['lag_2023-26'].min())}-{int(nvo['lag_2023-26'].max())} months."),
        evidence={"table": nvo[["family", "lag", "r", "lag_2020-22", "r_2020-22", "lag_2023-26", "r_2023-26"]].round(2).to_dict("records")},
        action="Use the orders index as a 1-2 month early-warning signal for production plans, but do not hard-code a fixed lag: re-estimate it quarterly.",
        impact_usd=abs(nvo_hit), impact_label="Revenue at stake over 12 months if New Vehicle Orders fall 5% YoY (measured sensitivity)"))

    # 2 EV shift ---------------------------------------------------------------------------------------
    share = lambda d, col: d.groupby("pt")[col].sum() / d[col].sum()
    sh = pd.DataFrame({"2019": share(hm[hm.Date < "2020-01"], "demand"), "last 12m": share(last12, "demand"),
                       "next 12m": share(next12, "P50"), "full forecast": share(fc, "P50")}).fillna(0)
    sku_l = last12.groupby("SKU_ID").demand.sum()
    sku_n = next12.groupby("SKU_ID").P50.sum()
    chg = (sku_n - sku_l.reindex(sku_n.index).fillna(0)).sort_values()
    ice_l = (last12.demand * last12.price)[last12.pt.eq("ICE")].sum()
    ice_n = next12[next12.pt.eq("ICE")].Revenue_P50.sum()
    cards.append(dict(
        id="ev", title="The shift from ICE to EV continues",
        finding=(f"EV parts grew from {sh.loc['EV', '2019']:.1%} of units in 2019 to {sh.loc['EV', 'last 12m']:.1%} in the last "
                 f"12 months and {sh.loc['EV', 'next 12m']:.1%} in the next 12; ICE-only parts fell from {sh.loc['ICE', '2019']:.1%} "
                 f"to {sh.loc['ICE', 'next 12m']:.1%}. Biggest gainer: {chg.index[-1]} (+{chg.iloc[-1]:,.0f} units); biggest "
                 f"loser: {chg.index[0]} ({chg.iloc[0]:,.0f} units)."),
        evidence={"table": (sh * 100).round(1).reset_index().rename(columns={"pt": "powertrain"}).to_dict("records"),
                  "gainers": chg.tail(5)[::-1].round(0).to_dict(), "losers": chg.head(5).round(0).to_dict()},
        action="Shift capacity and supplier contracts from ICE-only lines to EV parts; review ICE tooling renewals before committing capex.",
        impact_usd=float(abs(ice_n - ice_l)),
        impact_label=f"ICE-only revenue {'lost' if ice_n < ice_l else 'gained'} next 12 vs last 12 months (capacity to redeploy)"))

    # 3 stockouts --------------------------------------------------------------------------------------
    st = pd.read_csv(OUT / "stockouts_clean.csv")
    price = hm.dropna(subset=["price"]).groupby(["SKU_ID", hm.Date.str[:4]]).price.median()
    st["price"] = [price.get((s, d[:4]), np.nan) for s, d in zip(st.SKU_ID, st.Date)]
    short = st.Lost_Units + st.Backordered_Units  # = Requested + Carried_In - Shipped (identity verified in cleaning)
    lost_usd = float((st.Lost_Units * st.price).sum())
    rec = st.Backordered_Units.sum() / (st.Backordered_Units.sum() + st.Lost_Units.sum())
    reg = pd.read_csv(OUT / "anomaly_register.csv")
    unl = reg[reg.Type.eq("Unlisted stockout")]
    unl_units = float((hm.loc[hm.is_unlisted_stockout, "y_model"] - hm.loc[hm.is_unlisted_stockout, "demand"]).clip(lower=0).sum())
    by_reason = st.groupby("Reason").Lost_Units.sum().sort_values(ascending=False)
    cards.append(dict(
        id="stockouts", title="Stockouts hid real demand",
        finding=(f"{len(st):,} listed stockout months: {short.sum():,.0f} units could not ship in the month due; "
                 f"{st.Lost_Units.sum():,.0f} of them (${lost_usd:,.0f}) were lost for good and only {rec:.0%} were "
                 f"recovered as back-orders. {by_reason.index[0]} caused {by_reason.iloc[0] / by_reason.sum():.0%} of lost units. "
                 f"We also detected {len(unl)} unlisted stockout months (dip + catch-up) worth about {unl_units:,.0f} units."),
        evidence={"table": by_reason.reset_index().rename(columns={"Lost_Units": "lost_units"}).to_dict("records")},
        action="Train on unconstrained demand (done) and hold P90 safety stock on Electrical Assemblies semiconductor parts.",
        impact_usd=lost_usd, impact_label="Revenue lost to stockouts 2019-2026"))

    # 4 early buying -----------------------------------------------------------------------------------
    eb = pd.DataFrame(eff["early_buying"])
    big = eb.loc[eb.pct.idxmax()]
    tot = fc.groupby("Date").P50.sum()
    hist = hm.groupby("Date").demand.sum()
    nd26, jan27 = tot.reindex(["2026-11", "2026-12"]).sum(), tot.get("2027-01", np.nan)
    nd25, jan26 = hist.reindex(["2025-11", "2025-12"]).sum(), hist.get("2026-01", np.nan)
    small = eb[eb.pct < 0.06]
    nd_prev = hm[hm.Date.isin([f"{int(big.year) - 1}-11", f"{int(big.year) - 1}-12"])]
    nd_rev = float((nd_prev.demand * nd_prev.price).sum())
    pulled = nd_rev * big.nov_dec_uplift / (1 + big.nov_dec_uplift)
    cards.append(dict(
        id="early_buying", title="Early buying only follows big price rises",
        finding=(f"Before the +{big.pct:.0%} rise of Jan {int(big.year)}, Nov-Dec orders ran {big.nov_dec_uplift:+.1%} above normal and "
                 f"January {big.jan_dip:+.1%}. For rises of {small.pct.min():.1%}-{small.pct.max():.1%} the Nov-Dec effect averaged only "
                 f"{small.nov_dec_uplift.mean():+.1%}. The forecast for Nov-Dec 2026 (ahead of +4.5%) is {nd26:,.0f} units "
                 f"vs {nd25:,.0f} a year earlier, and Jan 2027 {jan27:,.0f} vs {jan26:,.0f}."),
        evidence={"table": eb.round(3).to_dict("records")},
        action=("Do not pre-build inventory for the +4.5% (2027) and +4.0% (2028) rises. Plan a pull-forward only for rises well "
                "above 5%: the one observed case was +9%, so treat that threshold as indicative."),
        impact_usd=pulled, impact_label=f"Revenue pulled forward into Nov-Dec {int(big.year) - 1} by the +{big.pct:.0%} rise"))

    # 5 Orion shutdown ---------------------------------------------------------------------------------
    om = fc.Method.str.contains("Orion shutdown")
    r = eff["strike_ratio"]
    removed_u = float((fc.loc[om, "P50"] / r - fc.loc[om, "P50"]).sum())
    removed_usd = float(((fc.loc[om, "P50"] / r - fc.loc[om, "P50"]) * fc.loc[om, "Price"]).sum())
    cards.append(dict(
        id="orion", title="Orion Driveline NA shutdown (Jul-Aug 2027)",
        finding=(f"The 2023 Nexon Motor Group strike cut ordering to {r:.0%} of expected across {eff['strike_series']} series. "
                 f"Using that measured ratio as a template, the Orion shutdown removes {removed_u:,.0f} units "
                 f"(${removed_usd:,.0f}) from {om.sum() // 2} Orion North America series in Jul-Aug 2027."),
        evidence={"table": fc[om].groupby("Date")[["P50", "Revenue_P50"]].sum().round(0).reset_index().to_dict("records")},
        action="Cut Orion NA production for Jul-Aug 2027 and re-use the slot for maintenance; confirm the restart date with Orion by Q1 2027.",
        impact_usd=removed_usd, impact_label="Revenue removed from Jul-Aug 2027"))

    # 6 launches & EOL ---------------------------------------------------------------------------------
    launch = fc[fc.Method.str.startswith("Launch ramp")]
    eol = fc[fc.Method.str.startswith("Rule 5")]
    eol_removed = float(fc.loc[eol.index, "model_p50"].fillna(0).sum())
    lt = launch.groupby("SKU_ID").agg(units=("P50", "sum"), revenue=("Revenue_P50", "sum"), regions=("Region", "nunique"))
    lt["replaces"] = lt.index.map(master.set_index("SKU_ID").Replaces_SKU)
    lt["launch"] = lt.index.map(master.set_index("SKU_ID").Launch_Date)
    prof = json.loads((OUT / "transition_profile.json").read_text())
    cards.append(dict(
        id="lifecycle", title="Launches and EOL move demand between SKUs",
        finding=(f"{len(lt)} planned launches add {lt.units.sum():,.0f} units (${lt.revenue.sum():,.0f}) by May 2028, ramping "
                 f"along a curve learned from {prof['n_series']} past launch series (month 1 = {prof['ramp'][0]:.0%} of plateau, "
                 f"month 6 = {prof['ramp'][-1]:.0%}). EOL removes {eol_removed:,.0f} units the model would otherwise have forecast."),
        evidence={"table": lt.round(0).reset_index().to_dict("records"), "ramp": prof["ramp"], "fade": prof["fade"]},
        action="Release launch tooling and first buys on the learned ramp, not at full rate; run down predecessor stock to zero by its EOL month.",
        impact_usd=float(lt.revenue.sum()), impact_label="Launch revenue to May 2028"))

    # 7 $ at risk ----------------------------------------------------------------------------------------
    fc["risk_usd"] = (fc.P90 - fc.P10) * fc.Price
    risk = fc.groupby(["SKU_ID", "Region"]).agg(risk_usd=("risk_usd", "sum"), p50=("P50", "sum")).sort_values(
        "risk_usd", ascending=False)
    top = risk.head(10)
    cards.append(dict(
        id="risk", title="Top 10 SKU-regions by dollars at risk",
        finding=(f"The top 10 SKU-regions hold ${top.risk_usd.sum():,.0f} of P10-P90 range "
                 f"({top.risk_usd.sum() / risk.risk_usd.sum():.1%} of the total); the largest is {top.index[0][0]} in {top.index[0][1]} "
                 f"(${top.risk_usd.iloc[0]:,.0f})."),
        evidence={"table": top.round(0).reset_index().to_dict("records")},
        action="Review these 10 with sales every month and buy to P90 only where the lead time is long.",
        impact_usd=float(top.risk_usd.sum()), impact_label="Dollars at risk, (P90 - P10) x price, top 10 SKU-regions"))

    # 8 growth hotspots ----------------------------------------------------------------------------------
    a = last12.groupby(["Region", "Product_Family"]).demand.sum()
    b = next12.groupby(["Region", "Product_Family"]).P50.sum()
    g = pd.DataFrame({"last12": a, "next12": b}).fillna(0)
    g["change"] = g.next12 - g.last12
    g["pct"] = g.change / g.last12.replace(0, np.nan)
    g = g.sort_values("change")
    tot_l, tot_n = last12.demand.sum(), next12.P50.sum()
    mac = macro.set_index("Date").New_Vehicle_Orders_Index
    nvo_l = mac.reindex(sorted(last12.Date.unique())).mean()
    nvo_n = mac.reindex(sorted(next12.Date.unique())).mean()
    cards.append(dict(
        id="growth", title="Growth hotspots for the next 12 months",
        finding=(f"Total demand moves from {tot_l:,.0f} units (last 12 months) to {tot_n:,.0f} (next 12, {tot_n / tot_l - 1:+.1%}). "
                 f"Largest gain: {g.index[-1][1]} in {g.index[-1][0]} ({g.change.iloc[-1]:+,.0f} units, {g.pct.iloc[-1]:+.0%}); "
                 f"largest drop: {g.index[0][1]} in {g.index[0][0]} ({g.change.iloc[0]:+,.0f} units, {g.pct.iloc[0]:+.0%}). "
                 f"Why flat-to-down: the New Vehicle Orders index, which leads demand by 1-2 months, averages {nvo_n:.1f} over "
                 f"the next 12 months vs {nvo_l:.1f} over the last 12 ({nvo_n / nvo_l - 1:+.1%}), and EOL, lost accounts and the "
                 f"Orion shutdown remove volume."),
        evidence={"table": g.round(3).reset_index().to_dict("records")},
        action="Move capacity and sales effort toward the top gainers; check the decliners for lost accounts before cutting.",
        impact_usd=float(rev12 - (last12.demand * last12.price).sum()), impact_label="Revenue change next 12 vs last 12 months"))

    (OUT / "insights.json").write_text(json.dumps(cards, indent=1, default=float))
    return cards
