"""Phase I3: trace 10 random anomaly-register rows and 10 random forecast rows back to the raw data.
Writes docs/spot_checks.md. Run: python notebooks/spot_checks.py (needs data/)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ctower.clean.dates import parse_month  # noqa: E402
from ctower.clean.labels import map_region, norm_sku  # noqa: E402
from ctower.io import read_raw  # noqa: E402

OUT = ROOT / "outputs"
raw = read_raw("train")
raw["d"] = raw.Date.map(parse_month)
raw["s"] = norm_sku(raw.SKU_ID)
raw["r"] = map_region(raw.Region)
hm = pd.read_parquet(OUT / "history_model.parquet")
reg = pd.read_csv(OUT / "anomaly_register.csv")
fc = pd.read_parquet(OUT / "forecast.parquet")
rng = np.random.default_rng(7)
md = ["# Data-truth spot checks (Phase I3)\n", "Random rows traced back to `data/train.csv`. Seed 7.\n"]

# one row per type first (so every kind is seen), then random fill to 10
types = reg.Type.unique()
pick = reg.groupby("Type").sample(1, random_state=7)
pick = pick[~pick.Type.isin(["Listed stockout"])].sample(10, random_state=7)
md.append("## Anomaly register\n")
for r in pick.itertuples():
    lines = raw[(raw.d == r.Date) & (raw.s == r.SKU_ID) & (raw.r == r.Region)]
    h = hm[(hm.Date == r.Date) & (hm.SKU_ID == r.SKU_ID) & (hm.Region == r.Region)]
    ctx = hm[(hm.SKU_ID == r.SKU_ID) & (hm.Region == r.Region) & (hm.Date >= f"{int(r.Date[:4]) - 1}{r.Date[4:]}")
             & (hm.Date <= f"{int(r.Date[:4])}{r.Date[4:]}")].demand.fillna(-1).astype(int).tolist()[-7:]
    md.append(f"### {r.Type}: {r.SKU_ID} | {r.Region} | {r.Date}\n")
    md.append(f"- Reason: {r.Reason}. Action: {r.Action}.")
    md.append(f"- Raw lines: " + ("; ".join(f"units={a} price={b} revenue={c} region_raw='{g}'"
                                           for a, b, c, g in zip(lines.Units_Sold, lines.Unit_Price_USD, lines.Revenue_USD, lines.Region))
                                 or "none (missing row)"))
    if len(h):
        x = h.iloc[0]
        md.append(f"- Clean: shipped={x.shipped}, demand={x.demand}, level={x.level:.1f}, y_model={x.y_model:.1f}, "
                  f"weight={x.weight}, flags={x.unit_flag or '-'} / {x.price_flag or '-'}")
    md.append(f"- Demand, previous 6 months and this month (-1 = gap): {ctx}\n")

md.append("\n## Forecast rows\n")
fp = fc.sample(10, random_state=7)
for r in fp.itertuples():
    h = hm[(hm.SKU_ID == r.SKU_ID) & (hm.Region == r.Region)]
    same = h[h.Month == int(r.Date[5:])].sort_values("Date").demand.tail(3).tolist()
    l12 = h[h.Date >= "2025-11"].demand
    md.append(f"### {r.SKU_ID} | {r.Region} | {r.Date}: forecast {r.Units_Sold_Forecast} (P10 {r.P10:.0f}, P90 {r.P90:.0f})\n")
    md.append(f"- Method: {r.Method}. Customer {r.Customer_Name}, {r.Sales_Channel}.")
    md.append(f"- Same calendar month in the last 3 years: {same}. Last 12 months mean {l12.mean():.1f}, "
              f"zero months {int((l12 == 0).sum())}/12.")
    drv = ", ".join(f"{getattr(r, f'driver{j}')} {getattr(r, f'driver{j}_units'):+.1f}" for j in range(1, 4)
                    if isinstance(getattr(r, f"driver{j}"), str))
    md.append(f"- Top drivers (units): {drv or '-'}\n")

(ROOT / "docs" / "spot_checks.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))
