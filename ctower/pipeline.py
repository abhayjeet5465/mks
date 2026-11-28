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


def load_clean():
    import pandas as pd
    p = pd.read_parquet(OUT / "history_clean.parquet")
    master = pd.read_csv(OUT / "sku_master_clean.csv", keep_default_na=False).replace("", None)
    events = pd.read_csv(OUT / "events_clean.csv")
    em = pd.read_csv(OUT / "event_month.csv")
    return p, master, events, em


def stage_anomalies():
    from . import anomalies
    p, master, events, em = load_clean()
    reg, hm, eff = anomalies.run(p, master, events, em)
    tick(f"anomalies: {len(reg):,} register rows, {reg.Type.nunique()} types; strike ratio {eff['strike_ratio']:.2f}")


def stage_drivers():
    import pandas as pd
    from . import drivers
    hm = pd.read_parquet(OUT / "history_model.parquet")
    macro = pd.read_csv(OUT / "macro_clean.csv")
    _, master, _, _ = load_clean()
    cols = [c for c in macro.columns if c not in ("Date", "Year", "Month")]
    best = drivers.run(hm, macro, master, cols)
    top = best.loc[best.groupby("family").r.apply(lambda s: s.abs().idxmax())]
    tick("drivers: " + "; ".join(f"{r.family[:12]}<-{r.indicator[:14]} lag{r.lag} r={r.r:.2f}" for r in top.itertuples()))


def load_panel():
    import pandas as pd
    from .features import Panel, categories
    _, master, events, em = load_clean()
    hm = pd.read_parquet(OUT / "history_model.parquet")
    macro = pd.read_csv(OUT / "macro_clean.csv")
    P = Panel(hm, master, macro, em, events)
    return P, categories(P)


def final_config():
    from .backtest import FINAL
    f = OUT / "final_config.json"
    if f.exists():
        cfg = json.loads(f.read_text())
        cfg["drop"] = tuple(cfg.get("drop", ()))
        return cfg
    return FINAL


def stage_backtest():
    from . import backtest
    P, cats = load_panel()
    met, cal, cov = backtest.run(P, cats, final_config())
    a = met[(met.origin == "all") & (met.dim == "all")].set_index("model")
    tick("backtest WAPE: " + ", ".join(f"{m}={a.loc[m, 'wape']:.3f}" for m in a.index)
         + f" | bias final={a.loc['final', 'bias']:+.3f} | coverage " + ", ".join(f"{k}={v['calibrated']:.2f}" for k, v in cov.items()))


def stage_forecast():
    import numpy as np
    import pandas as pd
    from . import rules
    from .backtest import FIRST_ORIGIN, STEP, apply_calibration
    from .features import build, build_many
    from .io import read_raw
    from .models import gbm

    P, cats = load_panel()
    cfg = final_config()
    O = P.T_hist - 1
    tr = build_many(P, range(FIRST_ORIGIN, O, STEP), cap=O)
    fe = build(P, O, target=False)
    tick(f"final fit: {len(tr):,} training rows, {len(fe):,} forecast rows")
    models = {k: gbm.train(tr, cats, k, rounds=cfg["rounds"], drop=cfg["drop"], **cfg["lgb"])
              for k in ("p50", "mean", "p10", "p90")}
    pr = {k: gbm.predict(m, fe, cats) for k, m in models.items()}
    fe["pred_final"] = (1 - cfg["blend_w"]) * pr["p50"] + cfg["blend_w"] * pr["mean"]
    fe["p10"], fe["p90"] = pr["p10"], pr["p90"]
    cal = json.loads((OUT / "calibration.json").read_text())["scale_by_horizon"]
    fe["p10"], fe["p90"] = apply_calibration(fe, cal)
    keys = P.keys.iloc[fe.si].reset_index(drop=True)
    fc = pd.DataFrame({"Date": np.array(P.months)[fe.t], "SKU_ID": keys.SKU_ID, "Region": keys.Region,
                       "p10": fe.p10, "p50": fe.pred_final, "p90": fe.p90, "model_p50": pr["p50"],
                       "model_mean": pr["mean"], "h": fe.h})
    tick("final models trained")

    # explainability: top-5 drivers per row from the P50 model (contributions converted to units)
    contrib, names = gbm.contrib(models["p50"], fe, cats)
    c = contrib[:, :-1] * fe.scale.to_numpy()[:, None]
    top = np.argsort(-np.abs(c), axis=1)[:, :5]
    for j in range(5):
        fc[f"driver{j + 1}"] = np.array(names)[top[:, j]]
        fc[f"driver{j + 1}_units"] = np.take_along_axis(c, top[:, [j]], axis=1)[:, 0]
    fc["base_units"] = contrib[:, -1] * fe.scale.to_numpy()
    imp = pd.DataFrame({"feature": models["p50"].feature_name(),
                        "gain": models["p50"].feature_importance("gain")}).sort_values("gain", ascending=False)
    imp["share"] = imp.gain / imp.gain.sum()
    imp.to_csv(OUT / "feature_importance.csv", index=False)

    _, master, _, _ = load_clean()
    hm = pd.read_parquet(OUT / "history_model.parquet")
    cycles = pd.read_csv(OUT / "cycles.csv")
    effects = json.loads((OUT / "event_effects.json").read_text())
    profile = rules.transition_profile(hm, master)
    (OUT / "transition_profile.json").write_text(json.dumps(profile, indent=1))
    test = read_raw("test")
    out = rules.apply(fc, test, hm, master, cycles, effects, profile)
    out.to_parquet(OUT / "forecast.parquet", index=False)
    out[["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]].to_csv(OUT / "submission.csv", index=False)
    tick(f"forecast: {len(out):,} rows, {out.Units_Sold_Forecast.sum():,} units; methods: "
         + "; ".join(f"{k[:40]}={v}" for k, v in out.Method.str.split(" x | \\+ ").str[0].value_counts().items()))


STAGES = ["clean", "anomalies", "drivers", "backtest", "forecast", "insights"]


def main(stages=None):
    """No args: run everything. Or pass stage names to resume from cached outputs, e.g. `anomalies`."""
    stages = stages or STAGES
    if "clean" in stages:
        rep = stage_clean().write(OUT)
        tick(f"DQ report: {len(rep)} issue types, {rep.rows_affected.sum():,} row-fixes")
    if "anomalies" in stages:
        stage_anomalies()
    if "drivers" in stages:
        stage_drivers()
    if "backtest" in stages:
        stage_backtest()
    if "forecast" in stages:
        stage_forecast()
    if "insights" in stages:
        from . import insights
        cards = insights.run()
        tick(f"insights: {len(cards)} cards")
    tick("done")


if __name__ == "__main__":
    main(sys.argv[1:])
