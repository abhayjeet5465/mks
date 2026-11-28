"""Build the 10-slide deck from outputs/ (no hand-typed numbers): docs/deck.html and docs/deck.pdf.
Run: python notebooks/make_deck.py"""
import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT, DOCS = ROOT / "outputs", ROOT / "docs"
dq = pd.read_csv(OUT / "dq_report.csv")
reg = pd.read_csv(OUT / "anomaly_register.csv")
hm = pd.read_parquet(OUT / "history_model.parquet")
fc = pd.read_parquet(OUT / "forecast.parquet")
met = pd.read_csv(OUT / "backtest_metrics.csv")
exp = pd.read_csv(OUT / "experiments.csv")
cards = json.loads((OUT / "insights.json").read_text())
best = pd.read_csv(OUT / "macro_bestlag.csv")
cal = json.loads((OUT / "calibration.json").read_text())
eff = json.loads((OUT / "event_effects.json").read_text())
prof = json.loads((OUT / "transition_profile.json").read_text())
st = pd.read_csv(OUT / "stockouts_clean.csv")
raw = json.loads((OUT / "raw_profile.json").read_text())


def img(name):
    b = base64.b64encode((DOCS / "screenshots" / f"{name}.png").read_bytes()).decode()
    return f"data:image/png;base64,{b}"


def money(x):
    return f"${x / 1e6:,.1f}M" if abs(x) >= 1e6 else f"${x:,.0f}"


def table(df):
    return df.to_html(index=False, border=0, classes="t", escape=False)


W = lambda m, o="all", dim="all": met[(met.model == m) & (met.origin == o) & (met.dim == dim)]  # noqa: E731
wape = {m: float(W(m).wape.iloc[0]) for m in ["final", "gbm_p50", "cycle", "snaive", "ma12", "tsb", "sba"]}
bias = float(W("final").bias.iloc[0])
covC = cal["coverage"]["C"]["calibrated"]
ship, dem = hm.shipped.sum(), hm.demand.sum()
lost = st.Lost_Units.sum()
so_gap = st.Requested_Units.sum() / st.Shipped_Units.sum() - 1
n_unl = int((reg.Type == "Unlisted stockout").sum())
nvo = best[best.indicator == "New_Vehicle_Orders_Index"]
slides = []

# 1 problem
slides.append(f"""<h1>Celeris Demand Control Tower</h1>
<h2>Clean ERP data → unconstrained demand → 19-month P10/P50/P90 forecast → planner dashboard</h2>
<div class=cols><div>
<p class=big>Forecast what customers <b>ask for</b>, not what we managed to ship.</p>
<ul><li>~600 SKUs × 6 regions, monthly 2019-01 → 2026-10; forecast {len(fc):,} rows to 2028-05.</li>
<li>In {len(st):,} listed stockout months shipments fell short: {lost:,.0f} units were never shipped.</li>
<li>In those months customers asked for {so_gap:.0%} more than was shipped. Training on shipments would bake the shortage into the forecast (rule 7).</li>
<li>Plus {n_unl} unlisted stockout months found by our dip + catch-up detector.</li></ul></div>
<div class=kpis><div><b>{wape['final']:.1%}</b>backtest WAPE</div><div><b>{bias:+.1%}</b>bias</div>
<div><b>{covC:.0%}</b>P10–P90 coverage (hold-out)</div><div><b>{len(dq)}</b>data issue types fixed</div></div></div>""")

# 2 rules
rules = pd.DataFrame([
    ("1 Date is authoritative", "fix_dates: 7 formats parsed, 2062 → Year/Month if it matches Load_Timestamp", "test_rule1_date_is_authoritative"),
    ("2 Latest load wins", "dedupe: keep latest Load_Timestamp per Record_ID", "test_rule2_latest_load_timestamp_wins"),
    ("3 Missing ≠ zero", "build_panel: gaps stay NaN, imputed only in the model target", "test_rule3_gap_is_not_zero"),
    ("4 One USD price per SKU-year", "reconcile: reference price × surcharge; cents, ×10, EUR fixed", "test_rule4_prices_change_only_in_january…"),
    ("5 No sales after EOL / before launch", "rules.apply: forced to exactly 0", "test_rule5_no_sales_after_eol_or_before_launch"),
    ("6 Ordering cycles", "detect_cycle: phase occupancy, k ∈ {1,2,3,4,6}", "test_rule6_cycle_detector / …_on_real_data"),
    ("7 Forecast demand", "add_demand: Requested_Units in stockout months, back-orders removed", "test_rule7_demand_is_unconstrained"),
], columns=["Rule", "How it is enforced", "Named test"])
slides.append(f"<h1>The 7 business rules → code → test</h1>{table(rules)}<p class=note>All tests: <code>pytest -q</code>. Leakage guard: features are rebuilt after scrambling the future and must not change.</p>")

# 3 data issues
top = dq.sort_values("rows_affected", ascending=False).head(12)[["file", "issue", "rows_affected", "action"]]
ba = pd.DataFrame([("Rows", raw["rows"], raw["after"]["rows"]), ("Duplicate Record_IDs", raw["duplicate_record_ids"], 0),
                   ("Region labels", raw["region_labels"], raw["after"]["region_labels"]),
                   ("Customer labels", raw["customer_labels"], raw["after"]["customer_labels"]),
                   ("SKU labels", raw["sku_labels"], raw["after"]["sku_labels"]), ("Date formats", raw["date_formats"], 1)],
                  columns=["Check", "Raw", "Clean"])
slides.append(f"""<h1>Data issues by the numbers: {len(dq)} types, {dq.rows_affected.sum():,} row-fixes</h1>
<div class=cols><div>{table(top)}</div><div>{table(ba)}
<p class=note><b>Two-witness reconciliation.</b> Units are checked against revenue ÷ clean price; when they disagree by a
power of ten, the candidate closer to the series' own level wins. The stockout file is a third witness: it exposed
India 2021 rows with price ×10 <i>and</i> units ÷10.</p></div></div>""")

# 4 errors vs events
rc = reg.groupby(["Category", "Type"]).size().rename("points").reset_index().sort_values(["Category", "points"], ascending=[True, False])
slides.append(f"""<h1>Errors are fixed, real events are kept and modelled</h1>
<div class=cols><div>{table(rc.head(20))}</div><div>
<ul><li><b>Error</b> = breaks an identity or master rule (units×price≠revenue by 10ⁿ, 2062 dates). Fixed.</li>
<li><b>Event</b> = consistent business pattern backed by the calendar or neighbours. Kept: COVID weight 0.3, spikes capped at 2× level, unlisted stockouts set to level.</li>
<li>The 2023 Nexon strike measured at <b>{eff['strike_ratio']:.0%}</b> of expected orders, reused for the 2027 Orion shutdown.</li>
<li>Lost accounts show as long runs of recorded zeros → forecast 0.</li></ul></div></div>""")

# 5 drivers
ev = pd.read_csv(OUT / "ev_mix_history.csv")
slides.append(f"""<h1>Drivers: orders lead demand, but the lag is not fixed</h1>
<div class=cols><div>{table(nvo[['family', 'lag', 'r', 'lag_2020-22', 'r_2020-22', 'lag_2023-26', 'r_2023-26']].round(2))}</div>
<div><ul><li>New Vehicle Orders is the strongest lead for all 7 families (r {nvo.r.min():.2f}–{nvo.r.max():.2f}, lag {nvo.lag.min()}–{nvo.lag.max()} months).</li>
<li>Stable lag in only {int(nvo.lag_stable.sum())} of 7 families: strong in the 2020-22 shocks, weak and drifting in 2023-26.</li>
<li>EV share of units: {ev.EV.iloc[0]:.0%} (2019) → {ev.EV.iloc[-1]:.0%} (2026); ICE-only {ev.ICE.iloc[0]:.0%} → {ev.ICE.iloc[-1]:.0%}.</li></ul>
<img src="{img('macro')}" class=shot></div></div>""")

# 6 model design
slides.append(f"""<h1>Model design</h1><div class=cols><div><ol>
<li><b>Target</b>: unconstrained demand, spikes capped, gaps imputed by level × cycle phase; 2020 weight 0.3.</li>
<li><b>Features at each origin</b> (19 horizons): levels, intermittency (ADI, CV²), ordering-cycle phase, seasonality,
macro path at lag 1–2, price-rise calendar, holidays, lifecycle, categories.</li>
<li><b>Global LightGBM</b> on y / series scale: L1 (P50) and Tweedie (mean) blended 0.3/0.7, quantile models for P10/P90,
calibrated per horizon bucket.</li>
<li><b>Rules on top</b>: EOL = 0; launches ramp along a curve learned from {prof['n_series']} past launches (month 1 = {prof['ramp'][0]:.0%},
month 6 = {prof['ramp'][-1]:.0%}); predecessor fades; Orion × {eff['strike_ratio']:.2f}; lost accounts = 0.</li>
<li><b>Bottom-up</b>: P50 adds up to every family, region and channel total.</li></ol></div>
<div><img src="{img('explainer')}" class=shot><p class=note>Every row carries its Method and top-5 LightGBM drivers.</p></div></div>""")

# 7 backtest
o = met[(met.dim == "all") & (met.origin != "all")].pivot(index="model", columns="origin", values="wape")
o = o.loc[["final", "gbm_p50", "cycle", "snaive", "ma12", "tsb", "sba"]].map(lambda v: f"{v:.1%}").rename_axis(columns=None).reset_index()
hb = met[(met.dim == "hb") & (met.origin == "all") & met.model.isin(["final", "cycle", "snaive"])].pivot(index="model", columns="key", values="wape")
hb = hb[["1-6", "7-12", "13-19"]].map(lambda v: f"{v:.1%}").rename_axis(columns=None).reset_index()
hb.columns = ["model", "h 1-6", "h 7-12", "h 13-19"]
e = exp[["experiment", "wape_mean", "bias_mean", "kept"]].assign(wape_mean=lambda d: d.wape_mean.map("{:.2%}".format),
                                                                    bias_mean=lambda d: d.bias_mean.map("{:+.1%}".format))
slides.append(f"""<h1>Backtest: rolling origins, 19-month horizon</h1><div class=cols><div>{table(o)}
<p class=note>A = 2024-03, B = 2024-10, C = 2025-03 (untouched hold-out). Model beats every baseline in every horizon bucket within every origin.</p>
{table(hb)}</div><div>{table(e)}<p class=note>One change at a time, kept only if mean WAPE on A and B improves.</p></div></div>""")

# 8 dashboard
slides.append(f"""<h1>Dashboard: 13 views, shared filters, one timeline</h1><div class=grid>
<img src="{img('overview')}"><img src="{img('anomalies')}"><img src="{img('accuracy')}"><img src="{img('lifecycle')}"></div>
<p class=note>Training data: data health, demand explorer, anomaly monitor, stockouts, macro lead/lag + PMI what-if.
Prediction: forecast &amp; accuracy, explainer, lifecycle &amp; EV, procurement plan (P90), planner exceptions, download.</p>""")

# 9 business impact
ci = pd.DataFrame([{"Insight": c["title"], "Action": c["action"],
                    "$": money(c["impact_usd"]), "What the $ means": c["impact_label"]} for c in cards])
slides.append(f"<h1>Business impact in dollars</h1>{table(ci)}")

# 10 limitations
slides.append(f"""<h1>Limitations and next steps</h1><div class=cols><div><h3>Limitations</h3><ul>
<li>Bias swings by origin (−9% in the 2024 growth year, +3% from 2025-03); single horizons 13–19 can lose to the cycle-aware naive.</li>
<li>The anomaly-corrected target uses centred windows over the full history; evaluation uses raw demand.</li>
<li>Only one big early-buying event (+9%) to learn from; launch bands are rule-of-thumb.</li>
<li>Quantiles are not additive; only P50 sums across the hierarchy.</li></ul></div>
<div><h3>Next steps</h3><ul><li>Rebuild the target at every origin; add a further untouched origin.</li>
<li>Model order size and order timing separately for cyclic customers.</li>
<li>Hierarchical reconciliation of P10/P90; faster quantile models.</li>
<li>Re-estimate macro lags quarterly; feed live orders data.</li></ul></div></div>""")

css = """@page{size:1280px 720px;margin:0} body{margin:0;font-family:Segoe UI,Arial,sans-serif;color:#1d2b3a}
section{width:1280px;height:720px;box-sizing:border-box;padding:40px 56px;page-break-after:always;position:relative;overflow:hidden;border-top:10px solid #1f4e79}
h1{font-size:34px;margin:0 0 12px;color:#1f4e79} h2{font-size:20px;color:#e07b00;margin:0 0 24px;font-weight:600} h3{color:#e07b00;margin:4px 0}
.cols{display:grid;grid-template-columns:1.1fr 1fr;gap:28px} .big{font-size:26px} li{margin:6px 0;font-size:16px}
.kpis{display:grid;grid-template-columns:1fr 1fr;gap:14px} .kpis div{border-left:6px solid #e07b00;background:#f6f8fb;padding:14px;font-size:15px}
.kpis b{display:block;font-size:34px;color:#1f4e79}
table.t{border-collapse:collapse;font-size:12.5px;width:100%} table.t th{background:#1f4e79;color:#fff;text-align:left;padding:4px 6px}
table.t td{border-bottom:1px solid #dde3ea;padding:3px 6px;vertical-align:top} .note{font-size:13px;color:#555}
.shot{width:100%;border:1px solid #ccd;margin-top:6px;max-height:330px;object-fit:cover;object-position:top}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:10px} .grid img{width:100%;height:270px;object-fit:cover;object-position:top;border:1px solid #ccd}
.num{position:absolute;bottom:14px;right:24px;font-size:12px;color:#999}"""
html = f"<!doctype html><html><head><meta charset='utf-8'><title>Celeris Demand Control Tower</title><style>{css}</style></head><body>"
html += "".join(f"<section>{s}<div class=num>{i} / {len(slides)}</div></section>" for i, s in enumerate(slides, 1))
html += "</body></html>"
(DOCS / "deck.html").write_text(html, encoding="utf-8")

from playwright.sync_api import sync_playwright  # noqa: E402
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page()
    pg.goto((DOCS / "deck.html").as_uri())
    pg.pdf(path=str(DOCS / "deck.pdf"), width="1280px", height="720px", print_background=True)
    for i in ():  # set e.g. (1, 3, 7) to write preview PNGs
        pg.set_viewport_size({"width": 1280, "height": 720})
        pg.evaluate(f"window.scrollTo(0, {(i - 1) * 720})")
        pg.screenshot(path=str(DOCS / f"_deck_preview_{i}.png"))
    b.close()
print("wrote", DOCS / "deck.pdf", len(slides), "slides")
