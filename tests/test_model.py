import json

import numpy as np
import pandas as pd
import pytest

from ctower.anomalies import detect_cycle, phase_prob
from ctower.config import OUT
from ctower.models.baselines import croston_sba, tsb


@pytest.fixture(scope="module")
def panel():
    from ctower.pipeline import load_panel
    return load_panel()[0]


def test_no_leakage_features_ignore_the_future(panel):
    """Perturb every value after the origin; features at that origin must not change."""
    from ctower.features import build
    o = 70
    a = build(panel, o)
    saved = panel.Y.copy()
    try:
        panel.Y[:, o + 1:] = panel.Y[:, o + 1:] * 7 + 3
        b = build(panel, o)
    finally:
        panel.Y = saved
    feats = [c for c in a.columns if c not in ("y", "target", "weight", "actual")]
    pd.testing.assert_frame_equal(a[feats], b[feats])
    assert not np.allclose(a.y.fillna(0), b.y.fillna(0))  # the target did move


def test_rule6_cycle_detector():
    t = np.arange(24)
    X = np.stack([(t % 3 == 1).astype(float), (t % 2 == 0).astype(float), np.ones(24)])
    k, occ, acc = detect_cycle(X, t)
    assert k.tolist() == [3, 2, 1]
    assert phase_prob(k, occ, 25).tolist() == [1.0, 0.0, 1.0]   # 25 % 3 == 1 -> on; 25 odd -> off
    assert phase_prob(k, occ, 27).tolist() == [0.0, 0.0, 1.0]


def test_intermittent_baselines():
    Y = np.array([[0, 10, 0, 10, 0, 10, 0, 10.0]])
    assert 3 < croston_sba(Y)[0] < 6
    assert 2 < tsb(Y)[0] < 7
    dead = np.array([[10, 10, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0.0]])
    assert tsb(dead)[0] < croston_sba(dead)[0]  # TSB decays for a dead series


# ---- output contract ------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def sub():
    return pd.read_csv(OUT / "submission.csv")


@pytest.fixture(scope="module")
def fc():
    return pd.read_parquet(OUT / "forecast.parquet")


def test_submission_contract(sub):
    from ctower.config import DATA
    assert list(sub.columns) == ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]
    assert len(sub) == 58219
    assert sub.Units_Sold_Forecast.notna().all()
    assert (sub.Units_Sold_Forecast >= 0).all() and sub.Units_Sold_Forecast.dtype.kind == "i"
    if (DATA / "test.csv").exists():
        test = pd.read_csv(DATA / "test.csv", dtype=str)
        assert (sub[["Date", "SKU_ID", "Region"]].astype(str).to_numpy() == test[["Date", "SKU_ID", "Region"]].to_numpy()).all()


def test_rule5_no_sales_after_eol_or_before_launch(fc):
    m = pd.read_csv(OUT / "sku_master_clean.csv").set_index("SKU_ID")
    eol = fc.SKU_ID.map(m.EOL_Date)
    launch = fc.SKU_ID.map(m.Launch_Date)
    dead = (eol.notna() & (fc.Date > eol)) | (fc.Date < launch)
    assert dead.sum() > 0 and (fc.loc[dead, "Units_Sold_Forecast"] == 0).all()


def test_quantiles_ordered(fc):
    assert (fc.P10 <= fc.P50 + 1e-9).all() and (fc.P50 <= fc.P90 + 1e-9).all()


def test_hierarchy_adds_up(fc, sub):
    """Bottom-up P50: the submission is the rounded P50 of the forecast table, row for row, and every
    family/region aggregate in the dashboard equals the sum of its submission rows."""
    j = sub.merge(fc[["Date", "SKU_ID", "Region", "P50", "Product_Family"]], on=["Date", "SKU_ID", "Region"],
                  validate="one_to_one")
    assert len(j) == len(sub) and (j.Units_Sold_Forecast == np.round(j.P50).astype(int)).all()
    m = pd.read_csv(OUT / "sku_master_clean.csv").set_index("SKU_ID").Product_Family
    by_master = sub.groupby(sub.SKU_ID.map(m)).Units_Sold_Forecast.sum()
    by_dash = fc.groupby("Product_Family").Units_Sold_Forecast.sum()
    pd.testing.assert_series_equal(by_master.sort_index(), by_dash.sort_index(), check_names=False)


def test_orion_shutdown_applied(fc):
    m = fc.Customer_Name.eq("Orion Driveline") & fc.Region.eq("North America") & fc.Date.isin(["2027-07", "2027-08"])
    assert m.any() and fc.loc[m, "Method"].str.contains("Orion shutdown").all()


def test_launches_have_forecast(fc):
    launch = fc[fc.Method.str.startswith("Launch ramp")]
    assert launch.SKU_ID.nunique() == 3 and launch.Units_Sold_Forecast.sum() > 0


def test_model_beats_baselines_every_horizon():
    met = pd.read_csv(OUT / "backtest_metrics.csv")
    m = met[(met.origin == "all") & (met.dim == "hb")].pivot(index="key", columns="model", values="wape")
    base = m[["snaive", "ma12", "tsb", "sba", "cycle"]].min(axis=1)
    assert (m["final"] < base).all()


def test_model_beats_baselines_in_every_origin_and_bucket():
    b = pd.read_parquet(OUT / "backtest_predictions.parquet")
    b["hb"] = pd.cut(b.h, [0, 6, 12, 19])
    for (o, hb), g in b.groupby(["origin", "hb"], observed=True):
        w = lambda c: np.abs(g[c] - g.actual).sum() / g.actual.sum()  # noqa: E731
        best = min(w(c) for c in ["pred_cycle", "pred_snaive", "pred_ma12", "pred_tsb", "pred_sba"])
        assert w("pred_final") < best, (o, hb)


def test_rule6_cycle_changes_detected_on_real_data():
    cyc = pd.read_csv(OUT / "cycles.csv")
    reg = pd.read_csv(OUT / "anomaly_register.csv")
    assert {1, 2, 3} <= set(cyc.cycle_k)                       # monthly, bi-monthly and quarterly customers
    assert (reg.Type == "Ordering-cycle change").sum() > 0     # and the cycle changes over time


def test_insights_are_computed():
    cards = json.loads((OUT / "insights.json").read_text())
    assert len(cards) >= 8
    for c in cards:
        assert c["finding"] and c["action"] and np.isfinite(c["impact_usd"])
