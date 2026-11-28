"""Phase E3-E5: rolling-origin backtest (19-month horizon), metrics, experiments log, calibration.

`python -m ctower.backtest --experiments` runs the one-change-at-a-time experiment log.
The pipeline itself runs only the chosen configuration (FINAL)."""
import json
import sys
import time

import numpy as np
import pandas as pd

from .clean.dates import month_index
from .config import OUT
from .features import build, build_many
from .models import gbm
from .models.baselines import add_baselines

ORIGINS = {"A": "2024-03", "B": "2024-10", "C": "2025-03"}
STEP = 3
FIRST_ORIGIN = 24  # 2021-01: 24 months of history for every feature
CYCLE_FEATS = ["phase_prob", "cycle_exp", "cycle_k", "cycle_acc"]
FINAL = dict(blend_w=0.5, drop=(), rounds=300, lgb={})
BASELINES = ["pred_snaive", "pred_ma12", "pred_tsb", "pred_sba", "pred_cycle"]
HB = [0, 6, 12, 19]


def wape(y, p):
    return float(np.abs(p - y).sum() / y.sum())


def bias(y, p):
    return float((p - y).sum() / y.sum())


def frames(P, origin, step=STEP):
    O = month_index(origin) - P.t0
    tr = build_many(P, range(FIRST_ORIGIN, O, step), cap=O)
    te = build(P, O, horizon_cap=P.T_hist - 1)
    te = add_baselines(te[np.isfinite(te.actual)], P)
    return tr, te


def fit_predict(tr, te, cats, cfg, kinds=("p50", "mean")):
    out = {}
    for k in kinds:
        m = gbm.train(tr, cats, k, rounds=cfg["rounds"], drop=cfg["drop"], **cfg["lgb"])
        out[k] = gbm.predict(m, te, cats)
        out[f"model_{k}"] = m
    if "mean" in out:
        out["final"] = (1 - cfg["blend_w"]) * out["p50"] + cfg["blend_w"] * out["mean"]
    return out


def breakdown(te, cols):
    te = te.assign(hb=pd.cut(te.h, HB, labels=["1-6", "7-12", "13-19"]).astype(str),
                   iclass_name=te.iclass.map({0: "smooth", 1: "intermittent", 2: "erratic", 3: "lumpy"}))
    rows = []
    for by in ["all", "hb", "family", "region", "iclass_name", "h"]:
        groups = [("all", te)] if by == "all" else te.groupby(by)
        for key, g in groups:
            for c in cols:
                rows.append({"dim": by, "key": str(key), "model": c.replace("pred_", ""),
                             "wape": wape(g.actual, g[c]), "bias": bias(g.actual, g[c]),
                             "actual": float(g.actual.sum()), "n": len(g)})
    return pd.DataFrame(rows)


def run_origin(P, cats, name, cfg, quantiles=True):
    t0 = time.time()
    tr, te = frames(P, ORIGINS[name])
    kinds = ("p50", "mean", "p10", "p90") if quantiles else ("p50", "mean")
    out = fit_predict(tr, te, cats, cfg, kinds)
    te = te.assign(pred_gbm_p50=out["p50"], pred_gbm_mean=out["mean"], pred_final=out["final"])
    if quantiles:
        te = te.assign(p10=out["p10"], p90=out["p90"])
    te["origin"] = name
    print(f"  origin {name}: {len(tr):,} train rows, {len(te):,} test rows, {time.time() - t0:.0f}s", flush=True)
    return te, out


# ---------------------------------------------------------------------------------------------------
# calibration (E5): scale P10/P90 distances from the point forecast per horizon bucket
# ---------------------------------------------------------------------------------------------------
def fit_calibration(te, target=0.8):
    cal = {}
    te = te.assign(hb=pd.cut(te.h, HB, labels=["1-6", "7-12", "13-19"]).astype(str))
    for hb, g in te.groupby("hb"):
        lo, hi = g.pred_final - g.p10.clip(upper=g.pred_final), g.p90.clip(lower=g.pred_final) - g.pred_final
        best = 1.0
        for s in np.arange(0.5, 3.01, 0.05):
            cov = ((g.actual >= g.pred_final - s * lo) & (g.actual <= g.pred_final + s * hi)).mean()
            best = s
            if cov >= target:
                break
        cal[hb] = float(best)
    return cal


def apply_calibration(df, cal, point="pred_final"):
    hb = pd.cut(df.h, HB, labels=["1-6", "7-12", "13-19"]).astype(str)
    s = hb.map(cal).astype(float).to_numpy()
    p = df[point].to_numpy()
    lo = p - np.minimum(df.p10.to_numpy(), p)
    hi = np.maximum(df.p90.to_numpy(), p) - p
    return np.clip(p - s * lo, 0, None), p + s * hi


def coverage(te, lo, hi):
    return float(((te.actual >= lo) & (te.actual <= hi)).mean())


def pinball(y, q, a):
    d = y - q
    return float(np.mean(np.maximum(a * d, (a - 1) * d)))


def run(P, cats, cfg=FINAL):
    """Backtest the chosen configuration on A, B and C (C truncated at 2026-10)."""
    tes = {}
    for name in ORIGINS:
        tes[name], _ = run_origin(P, cats, name, cfg)
    cal = fit_calibration(tes["A"])
    for name, te in tes.items():
        te["p10_cal"], te["p90_cal"] = apply_calibration(te, cal)
    allte = pd.concat(tes.values(), ignore_index=True)
    cols = BASELINES + ["pred_gbm_p50", "pred_gbm_mean", "pred_final"]
    met = pd.concat([breakdown(te, cols).assign(origin=n) for n, te in tes.items()]
                    + [breakdown(allte, cols).assign(origin="all")], ignore_index=True)
    cov = {n: {"raw": coverage(te, te.p10, te.p90), "calibrated": coverage(te, te.p10_cal, te.p90_cal),
               "pinball_p10": pinball(te.actual, te.p10_cal, 0.1), "pinball_p90": pinball(te.actual, te.p90_cal, 0.9)}
           for n, te in tes.items()}
    allte["SKU_ID"] = P.keys.SKU_ID.to_numpy()[allte.si]
    allte["Date"] = np.array(P.months)[allte.t]
    keep = ["origin", "SKU_ID", "Date", "o", "t", "h", "family", "region", "channel", "customer", "iclass", "actual",
            "p10_cal", "p90_cal"] + cols
    allte[keep].to_parquet(OUT / "backtest_predictions.parquet", index=False)
    met.to_csv(OUT / "backtest_metrics.csv", index=False)
    (OUT / "calibration.json").write_text(json.dumps({"scale_by_horizon": cal, "coverage": cov}, indent=1))
    return met, cal, cov


# ---------------------------------------------------------------------------------------------------
# experiments log (E4): one change at a time, kept only if mean WAPE over origins A and B improves
# ---------------------------------------------------------------------------------------------------
def experiments(P, cats):
    base = dict(blend_w=0.0, drop=(), rounds=300, lgb={})
    fr = {n: frames(P, ORIGINS[n]) for n in ("A", "B")}
    log = []

    def evaluate(name, change, cfg, preds=None):
        res = {}
        for n, (tr, te) in fr.items():
            out = preds[n] if preds else fit_predict(tr, te, cats, cfg)
            p = (1 - cfg["blend_w"]) * out["p50"] + cfg["blend_w"] * out["mean"]
            if cfg.get("tsb_lumpy"):
                lumpy = te.iclass.to_numpy() == 3
                p = np.where(lumpy, 0.5 * p + 0.5 * te.pred_tsb.to_numpy(), p)
            res[n] = (wape(te.actual, p), bias(te.actual, p), out)
        w = np.mean([r[0] for r in res.values()])
        b = np.mean([r[1] for r in res.values()])
        print(f"  {name:28s} WAPE A={res['A'][0]:.4f} B={res['B'][0]:.4f} mean={w:.4f} bias={b:+.4f}", flush=True)
        return w, b, {n: r[2] for n, r in res.items()}, res

    w0, b0, preds, res = evaluate("baseline P50 (L1)", "-", base)
    best_w, cur, cur_preds = w0, dict(base), preds
    log.append(dict(step=0, experiment="baseline P50 (L1)", change="-", wape_A=res["A"][0], wape_B=res["B"][0],
                    wape_mean=w0, bias_mean=b0, kept=True))
    trials = [
        ("blend P50+mean w=0.3", dict(blend_w=0.3), False),
        ("blend P50+mean w=0.5", dict(blend_w=0.5), False),
        ("blend P50+mean w=0.7", dict(blend_w=0.7), False),
        ("mean model only (w=1)", dict(blend_w=1.0), False),
        ("TSB ensemble on lumpy", dict(tsb_lumpy=True), False),
        ("drop macro features", dict(drop=tuple(c for c in ["mx_" + c for c in P.macro_cols] + ["mx_nvo_l1", "mx_nvo_yoy"])), True),
        ("drop cycle features (ablation)", dict(drop=tuple(CYCLE_FEATS)), True),
        ("num_leaves 127", dict(lgb={"num_leaves": 127}), True),
        ("min_data_in_leaf 300", dict(lgb={"min_data_in_leaf": 300}), True),
        ("rounds 600", dict(rounds=600), True),
    ]
    for i, (name, change, retrain) in enumerate(trials, 1):
        cfg = {**cur, **change}
        if "lgb" in change:
            cfg["lgb"] = {**cur["lgb"], **change["lgb"]}
        w, b, preds, res = evaluate(name, change, cfg, None if retrain else cur_preds)
        kept = w < best_w and "ablation" not in name
        log.append(dict(step=i, experiment=name, change=json.dumps(change, default=str)[:120], wape_A=res["A"][0],
                        wape_B=res["B"][0], wape_mean=w, bias_mean=b, kept=kept))
        if kept:
            best_w, cur, cur_preds = w, cfg, preds
    pd.DataFrame(log).to_csv(OUT / "experiments.csv", index=False)
    (OUT / "final_config.json").write_text(json.dumps(cur, default=list, indent=1))
    return cur


if __name__ == "__main__":
    from .pipeline import load_panel
    P, cats = load_panel()
    if "--experiments" in sys.argv:
        experiments(P, cats)
