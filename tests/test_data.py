import numpy as np
import pandas as pd
import pytest

from src import load_config
from src.data import load_raw, yoy_rate


def test_load_raw_is_continuous_monthly():
    cfg = load_config()
    s = load_raw(cfg)
    # freq is month-start and there are no gaps
    assert s.index.freqstr == "MS"
    assert not s.isna().any()
    # strictly increasing dates
    assert s.index.is_monotonic_increasing


def test_yoy_rate_matches_manual():
    idx = pd.Series(
        np.arange(100, 124, dtype=float),
        index=pd.date_range("2020-01-01", periods=24, freq="MS"),
    )
    r = yoy_rate(idx)
    # month 13 vs month 1: (112-100)/100 = 12%
    assert r.iloc[12] == pytest.approx(12.0)
    # first 12 are NaN
    assert r.iloc[:12].isna().all()
