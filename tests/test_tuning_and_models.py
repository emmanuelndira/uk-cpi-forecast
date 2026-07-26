"""Tests for the cross-validation splitter, the new models and the backtest engine.

The splitter test is the important one: an off-by-one there would silently let the
learner train on its own validation data, which is precisely the failure that
time-series cross-validation exists to prevent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import load_config
from src.backtest import run_backtest
from src.models import Ets, QuantileGradientBoosting, SarimaX, build_models
from src.tuning import time_series_splits


def _seasonal_series(n: int = 180) -> pd.Series:
    idx = pd.date_range("2005-01-01", periods=n, freq="MS")
    trend = np.linspace(90, 130, n)
    seasonal = 1.5 * np.sin(2 * np.pi * np.arange(n) / 12)
    return pd.Series(trend + seasonal, index=idx, name="cpi_index")


def test_splits_never_train_on_the_future():
    """Every training index must precede every test index in the same fold."""
    for train_idx, test_idx in time_series_splits(120, n_splits=5, test_size=12):
        assert train_idx.max() < test_idx.min()
        assert len(test_idx) == 12


def test_splits_expand_and_do_not_overlap():
    """Training windows grow, and the test folds tile the end of the sample."""
    splits = list(time_series_splits(120, n_splits=5, test_size=12))
    assert len(splits) == 5
    sizes = [len(tr) for tr, _ in splits]
    assert sizes == sorted(sizes) and len(set(sizes)) == 5

    seen: set[int] = set()
    for _, test_idx in splits:
        assert not seen & set(test_idx.tolist())
        seen |= set(test_idx.tolist())


def test_splits_reject_impossible_configurations():
    with pytest.raises(ValueError):
        list(time_series_splits(20, n_splits=5, test_size=12))
    with pytest.raises(ValueError):
        list(time_series_splits(200, n_splits=0, test_size=12))


def test_ets_forecast_contract():
    """ETS must satisfy the same interface as every other model."""
    s = _seasonal_series()
    fc = Ets(load_config()).fit(s).forecast(12)
    assert len(fc) == 12
    assert fc.notna().all()
    assert fc.index[0] == s.index[-1] + pd.offsets.MonthBegin(1)
    # A rising seasonal series should not produce wild extrapolation.
    assert fc.min() > s.min() and fc.max() < s.max() * 1.5


def test_sarimax_forecast_contract():
    cfg = load_config()
    from src.data import load_raw

    s = load_raw(cfg).loc[:"2020-01-01"]
    fc = SarimaX(cfg).fit(s).forecast(12)
    assert len(fc) == 12
    assert fc.notna().all()
    assert fc.index[0] == s.index[-1] + pd.offsets.MonthBegin(1)


def test_quantile_model_returns_monotone_quantiles():
    """q05 <= q25 <= q50 <= q75 <= q95 at every horizon, or the intervals are nonsense."""
    cfg = load_config()
    qm = QuantileGradientBoosting(cfg).fit(_seasonal_series())
    q = qm.forecast_quantiles(12)

    cols = ["q05", "q25", "q50", "q75", "q95"]
    assert list(q.columns) == cols
    arr = q[cols].to_numpy()
    assert np.all(np.diff(arr, axis=1) >= 0)


def test_all_models_produce_horizon_length_forecasts():
    cfg = load_config()
    s = _seasonal_series()
    for name, model in build_models(cfg).items():
        if name == "sarimax":
            continue  # needs the real dated exogenous data, covered separately
        fc = model.fit(s).forecast(6)
        assert len(fc) == 6, name
        assert fc.notna().all(), name


def test_backtest_records_are_strictly_out_of_sample():
    """Every scored target month must fall after the origin that produced it."""
    cfg = load_config()
    from src.data import load_raw

    s = load_raw(cfg)
    cfg["backtest"]["initial_train_end"] = "2022-01-01"
    cfg["backtest"]["step_months"] = 12
    result = run_backtest(s, cfg, with_quantiles=False)

    rec = result.records
    assert not rec.empty
    assert (rec["target"] > rec["origin"]).all()
    # Horizon must equal the actual month gap between origin and target.
    gap = (
        (rec["target"].dt.year - rec["origin"].dt.year) * 12
        + (rec["target"].dt.month - rec["origin"].dt.month)
    )
    assert (gap == rec["horizon"]).all()


def test_backtest_summary_has_a_baseline_comparison():
    cfg = load_config()
    from src.data import load_raw

    cfg["backtest"]["initial_train_end"] = "2023-01-01"
    cfg["backtest"]["step_months"] = 12
    result = run_backtest(load_raw(cfg), cfg, with_quantiles=False)

    assert result.summary["models"]["seasonal_naive"]["index_mae_improvement_pct"] == 0.0
    for stats in result.summary["models"].values():
        assert stats["index_mae"] > 0
        assert stats["n_forecasts"] > 0
