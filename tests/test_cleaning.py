import numpy as np
import pandas as pd
import pytest

from ctower.clean.dates import parse_month
from ctower.clean.demand import build_panel
from ctower.clean.labels import canon_customers, map_channel, map_region, norm_sku
from ctower.clean.numeric import reconcile
from ctower.clean.train import dedupe, fix_dates
from ctower.config import OUT
from ctower.dq import DQLog


@pytest.mark.parametrize("raw,exp", [
    ("2024-03", "2024-03"), ("2024/03", "2024-03"), ("2024-03-01", "2024-03"), ("03-2024", "2024-03"),
    ("03/2024", "2024-03"), ("Mar 2024", "2024-03"), ("Mar-2024", "2024-03"), ("2024-13", None), ("junk", None),
])
def test_parse_month(raw, exp):
    assert parse_month(raw) == exp


def test_norm_sku():
    s = pd.Series(["pmp_023", "CSS31", "css-031", "HYD-018", "XX"])
    assert norm_sku(s).tolist() == ["PMP-023", "CSS-031", "CSS-031", "HYD-018", None]


def test_region_and_channel_maps():
    assert map_region(pd.Series(["  india ", "APAC", "ME&A", "N. America"])).tolist() == \
        ["India", "Asia Pacific", "Middle East & Africa", "North America"]
    assert map_channel(pd.Series(["T1 Distributor", "OEM Direct", "After-market", "EXPORT"])).tolist() == \
        ["Tier-1 Distributor", "Direct OEM", "Aftermarket", "Export"]


def test_customer_canonicaliser():
    names = pd.Series(["Helios Auto Parts"] * 1000 + ["HELIOS AUTO PARTS", "Helios Auto Parts Inc.", "HeliosAuto Parts",
                                                      "Helis Auto Parts", "Totally Different Co"])
    m = canon_customers(names)
    assert {m[k] for k in ["HELIOS AUTO PARTS", "Helios Auto Parts Inc.", "HeliosAuto Parts", "Helis Auto Parts"]} == \
        {"Helios Auto Parts"}
    assert m["Totally Different Co"] is None


def _raw(**kw):
    base = dict(Record_ID="CEL-1", Date="2024-03", Year="2024", Month="3", Load_Timestamp="2024-04-02 01:00:00")
    base.update(kw)
    return base


def test_rule1_date_is_authoritative():
    t = pd.DataFrame([_raw(Year="2023", Month="7"), _raw(Record_ID="CEL-2", Date="2062-03", Year="2026", Month="3",
                                                         Load_Timestamp="2026-04-01 00:00:00")])
    out = fix_dates(t, DQLog())
    assert out.Date.tolist() == ["2024-03", "2026-03"]
    assert out.Year.tolist() == ["2024", "2026"] and out.Month.tolist() == [3, 3]


def test_rule2_latest_load_timestamp_wins():
    t = pd.DataFrame([_raw(Units_Sold="10", Load_Timestamp="2024-04-02 01:00:00"),
                      _raw(Units_Sold="12", Load_Timestamp="2024-04-20 01:00:00"),
                      _raw(Record_ID="CEL-2", Units_Sold="5")])
    out = dedupe(t, DQLog())
    assert len(out) == 2
    assert out.set_index("Record_ID").loc["CEL-1", "Units_Sold"] == "12"


def test_rule3_gap_is_not_zero():
    agg = pd.DataFrame({"Date": ["2024-01", "2024-02", "2024-04"], "SKU_ID": "A-001", "Region": "India",
                        "units": [5.0, 0.0, 7.0], "Customer_Name": "c", "Sales_Channel": "Export",
                        "Product_Family": "f", "n_lines": 1})
    p = build_panel(agg, DQLog()).set_index("Date")
    assert p.loc["2024-02", "units"] == 0 and not p.loc["2024-02", "Is_Gap"]   # a real zero stays zero
    assert np.isnan(p.loc["2024-03", "units"]) and p.loc["2024-03", "Is_Gap"]   # a missing row is NaN, not 0


def test_reconciliation_fixture():
    """Series level ~50 units at $100. Row 2: units x100. Row 3: price in cents. Row 4: India x10 price + units /10.
    Row 5: zero price. Row 6: blank units recovered from revenue. Row 7: negative units."""
    rows = [("50", "100.0", "5000.0", "Europe")] * 3 + [("50", "100.0", "5000.0", "India")] * 3 + [
        ("5000", "100.0", "5000.0", "Europe"),
        ("50", "10000.0", "5000.0", "Europe"),
        ("5", "1000.0", "5000.0", "India"),
        ("50", "0.0", "0.0", "Europe"),
        ("", "100.0", "4800.0", "Europe"),
        ("-50", "100.0", "-5000.0", "Europe"),
    ]
    df = pd.DataFrame(rows, columns=["Units_Sold", "Unit_Price_USD", "Revenue_USD", "Region"])
    df["Date"], df["Year"], df["SKU_ID"], df["Record_ID"] = "2021-03", "2021", "A-001", [f"R{i}" for i in range(len(df))]
    dq = DQLog()
    out = reconcile(df, dq)
    assert out.price.eq(100).all()
    assert out.units.tolist()[6:] == [50, 50, 50, 50, 48, 50]
    assert np.allclose(out.revenue, out.units * out.price)
    issues = set(dq.frame().issue)
    assert {"Units x100 vs revenue", "Price recorded in cents (x100)", "India 2021: units /10 alongside price x10",
            "Zero price on non-zero units", "Units missing, recovered from revenue", "Negative units"} <= issues


# ---- contract tests on the cleaned outputs --------------------------------------------------------
@pytest.fixture(scope="module")
def hist():
    return pd.read_parquet(OUT / "history_clean.parquet")


def test_one_row_per_key(hist):
    assert not hist.duplicated(["Date", "SKU_ID", "Region"]).any()


def test_no_negative_values(hist):
    assert (hist.shipped.dropna() >= 0).all() and (hist.demand.dropna() >= 0).all()


def test_six_regions_four_channels(hist):
    assert set(hist.Region) == {"North America", "Europe", "Asia Pacific", "India", "Latin America",
                                "Middle East & Africa"}
    assert set(hist.Sales_Channel) == {"Direct OEM", "Tier-1 Distributor", "Aftermarket", "Export"}


def test_rule4_one_price_per_sku_month(hist):
    h = hist.dropna(subset=["price"])
    assert (h.groupby(["SKU_ID", "Date"]).price.nunique() == 1).all()


def test_rule4_prices_change_only_in_january_or_surcharge(hist):
    """Rule 4: a SKU's price changes only on 1 January, apart from the listed H2-2022 surcharge."""
    h = hist.dropna(subset=["price"]).groupby(["SKU_ID", "Date"]).price.first().reset_index()
    h["prev"] = h.groupby("SKU_ID").price.shift()
    changed = h[h.prev.notna() & ((h.price / h.prev - 1).abs() > 1e-6)]
    ok = changed.Date.str.endswith("-01") | changed.Date.isin(["2022-07", "2023-01"])
    assert len(changed) and ok.all(), changed[~ok].head()


def test_rule7_demand_is_unconstrained(hist):
    s = hist[hist.Is_Stockout]
    assert (s.demand == s.Requested_Units).all()


def test_dq_report_has_25_issue_types():
    dq = pd.read_csv(OUT / "dq_report.csv")
    assert len(dq) >= 25 and dq[["file", "issue", "rows_affected", "action"]].notna().all().all()
