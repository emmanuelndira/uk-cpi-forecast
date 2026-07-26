import numpy as np
import pandas as pd
import pytest

from src import load_config
from src.evaluate import index_metrics, mae, mape, rmse
from src.models import SeasonalNaiveDrift, build_models


def test_metric_basic_values():
    a = pd.Series([100.0, 102.0, 104.0])
    p = pd.Series([101.0, 100.0, 104.0])
    assert mae(a, p) == pytest.approx((1 + 2 + 0) / 3)
    assert rmse(a, p) == pytest.approx(np.sqrt((1 + 4 + 0) / 3))
    assert mape(a, p) > 0


def test_index_metrics_aligns_on_dates():
    idx = pd.date_range("2020-01-01", periods=4, freq="MS")
    a = pd.Series([1.0, 2, 3, 4], index=idx)
    p = pd.Series([1.0, 2, 3], index=idx[:3])
    m = index_metrics(a, p)
    assert m["n"] == 3
    assert m["mae"] == pytest.approx(0.0)


def test_seasonal_naive_forecast_shape_and_index():
    s = pd.Series(
        100 + np.arange(36, dtype=float),
        index=pd.date_range("2018-01-01", periods=36, freq="MS"),
    )
    fc = SeasonalNaiveDrift(drift=True).fit(s).forecast(12)
    assert len(fc) == 12
    # forecast starts the month after the series ends
    assert fc.index[0] == s.index[-1] + pd.offsets.MonthBegin(1)
    # monotonic upward drift on a rising series
    assert fc.is_monotonic_increasing


def test_all_models_produce_horizon_length_forecasts():
    cfg = load_config()
    s = pd.Series(
        100 + np.arange(80, dtype=float) * 0.3
        + 2 * np.sin(np.arange(80) * np.pi / 6),
        index=pd.date_range("2015-01-01", periods=80, freq="MS"),
    )
    for name, model in build_models(cfg).items():
        fc = model.fit(s).forecast(6)
        assert len(fc) == 6, name
        assert fc.notna().all(), name
