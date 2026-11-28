import numpy as np
import pandas as pd
import pytest

from ctower.config import OUT


@pytest.fixture(scope="module")
def reg():
    return pd.read_csv(OUT / "anomaly_register.csv")


@pytest.fixture(scope="module")
def hm():
    return pd.read_parquet(OUT / "history_model.parquet")


def test_register_covers_ten_types_with_reason_and_action(reg):
    assert reg.Type.nunique() >= 10
    assert reg[["Type", "Category", "Reason", "Action"]].notna().all().all()
    assert set(reg.Category) <= {"error", "event", "master-data"}


def test_no_error_left_unfixed(reg, hm):
    """Every error type must be fixed in the cleaned data: unit-scale errors back near the series level,
    gaps never read as zero and always imputed in the model target."""
    errs = reg[reg.Category == "error"].merge(hm, on=["Date", "SKU_ID", "Region"], how="left")
    unit = errs[errs.Type.str.contains("Units|units")]
    ratio = unit.shipped / unit.level
    assert (ratio.between(0.05, 20) | (unit.shipped == 0)).mean() > 0.97
    gaps = errs[errs.Type == "Missing month (gap)"]
    assert gaps.demand.isna().all() and gaps.y_model.notna().all()


def test_model_target_complete(hm):
    assert hm.y_model.notna().all() and (hm.y_model >= 0).all()
    assert (hm.loc[hm.Year == 2020, "weight"] <= 0.3).all()


def test_spikes_capped_in_target(hm):
    s = hm[hm.is_spike]
    assert len(s) and (s.y_model <= 2 * s.level + 1e-6).all()
