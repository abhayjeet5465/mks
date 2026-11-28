"""One command: `python -m ctower.pipeline` rebuilds every artefact in outputs/."""
import json
import sys
import time

from .config import OUT
from .dq import DQLog

T0 = time.time()


def tick(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def stage_clean():
    from .clean.demand import add_demand, build_panel
    from .clean.events import clean_events
    from .clean.macro import clean_macro
    from .clean.master import clean_master
    from .clean.stockouts import clean_stockouts
    from .clean.train import clean_train

    dq = DQLog()
    master = clean_master(dq)
    events, event_month = clean_events(dq)
    macro, _ = clean_macro(dq)
    stock = clean_stockouts(dq)
    lines, agg, prof = clean_train(master, dq)
    panel = add_demand(build_panel(agg, dq), stock, dq)
    tick(f"cleaned: {len(lines):,} lines -> {len(agg):,} Date-SKU-Region rows; panel {len(panel):,}")

    OUT.mkdir(exist_ok=True)
    master.to_csv(OUT / "sku_master_clean.csv", index=False)
    events.to_csv(OUT / "events_clean.csv", index=False)
    event_month.to_csv(OUT / "event_month.csv", index=False)
    macro.to_csv(OUT / "macro_clean.csv", index=False)
    stock.to_csv(OUT / "stockouts_clean.csv", index=False)
    panel.to_parquet(OUT / "history_clean.parquet", index=False)
    prof["after"] = {
        "rows": int(len(agg)), "duplicate_record_ids": 0,
        "region_labels": int(agg.Region.nunique()), "channel_labels": int(agg.Sales_Channel.nunique()),
        "customer_labels": int(agg.Customer_Name.nunique()), "sku_labels": int(agg.SKU_ID.nunique()),
        "date_formats": 1, "missing_region": 0, "missing_family": 0, "missing_description": 0,
        "missing_units": int(panel.shipped.isna().sum()), "negative_units": 0,
        "units_by_year": {str(k): float(v) for k, v in agg.groupby(agg.Date.str[:4]).units.sum().items()},
    }
    (OUT / "raw_profile.json").write_text(json.dumps(prof, indent=1))
    return dq


def main(stages=None):
    dq = stage_clean()
    rep = dq.write(OUT)
    tick(f"DQ report: {len(rep)} issue types, {rep.rows_affected.sum():,} row-fixes")


if __name__ == "__main__":
    main(sys.argv[1:])
