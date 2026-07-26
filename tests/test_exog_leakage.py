"""Proof that the exogenous model cannot see the future.

The SARIMAX model beats the univariate SARIMA in the backtest. That claim is only
worth anything if the exogenous regressors genuinely contain no information from
after the forecast origin, so this file tries hard to catch leakage rather than
assuming its absence.

The central test is the strongest form available: corrupt every driver value after
the forecast origin with obvious nonsense, refit, and assert the forecast is bit for
bit identical. If any future value reached the model, the numbers would move.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import PROJECT_ROOT, load_config
from src.data import load_raw
from src.exog import build_exog_matrix, lag_exog, load_exog
from src.models import SarimaX


def _raw_path(cfg: dict) -> Path:
    p = Path(cfg["exogenous"]["raw_path"])
    return p if p.is_absolute() else PROJECT_ROOT / p


def _with_exog_path(cfg: dict, path: Path) -> dict:
    """Copy of the config pointing at a different exogenous CSV."""
    out = copy.deepcopy(cfg)
    out["exogenous"]["raw_path"] = str(path)
    return out


@pytest.fixture(scope="module")
def cfg() -> dict:
    return load_config()


@pytest.fixture(scope="module")
def series(cfg) -> pd.Series:
    return load_raw(cfg)


def test_lag_shifts_values_into_the_past(cfg):
    """After lagging by k, row t must hold the value originally at row t-k."""
    raw = load_exog(cfg)
    k = cfg["exogenous"]["lag_months"]
    lagged = lag_exog(raw, k)

    for col in raw.columns:
        lag_col = f"{col}_lag{k}"
        for t in range(k + 5, k + 40):
            assert lagged[lag_col].iloc[t] == raw[col].iloc[t - k] or (
                np.isnan(lagged[lag_col].iloc[t]) and np.isnan(raw[col].iloc[t - k])
            )


def test_lag_must_be_positive(cfg):
    """A zero or negative lag would admit contemporaneous or future data."""
    raw = load_exog(cfg)
    with pytest.raises(ValueError):
        lag_exog(raw, 0)
    with pytest.raises(ValueError):
        lag_exog(raw, -1)


def test_lag_is_at_least_the_forecast_horizon(cfg):
    """The configured lag must cover the whole horizon.

    If the lag were shorter than the horizon, the later forecast steps would need
    driver values from after the origin, and the model would need to forecast its own
    inputs. The design deliberately avoids that, so guard the invariant in the config.
    """
    assert cfg["exogenous"]["lag_months"] >= cfg["forecast"]["horizon"]
    assert cfg["exogenous"]["lag_months"] >= cfg["backtest"]["horizon"]


def test_future_exog_rows_only_reference_past_months(cfg, series):
    """Every driver value used for a future target month predates the origin."""
    origin = pd.Timestamp("2018-06-01")
    horizon = cfg["forecast"]["horizon"]
    k = cfg["exogenous"]["lag_months"]

    future_index = pd.date_range(
        origin + pd.offsets.MonthBegin(1), periods=horizon, freq="MS"
    )
    matrix = build_exog_matrix(cfg, future_index, as_of=origin)
    raw = load_exog(cfg)

    # Nothing should be missing, and each value must equal the raw value at t - k,
    # which by construction is at or before the origin.
    assert not matrix.isna().any().any()
    for target in future_index:
        source_month = target - pd.offsets.MonthBegin(k)
        assert source_month <= origin, "lagged source month is after the origin"
        for col in raw.columns:
            assert matrix.loc[target, f"{col}_lag{k}"] == pytest.approx(
                raw.loc[source_month, col]
            )


def test_forecast_unchanged_when_the_future_is_corrupted(cfg, series, tmp_path):
    """The decisive test: poison every driver value after the origin and refit.

    A model that reads the future would produce different numbers. An identical
    forecast is strong evidence that no post-origin information reaches it.
    """
    origin = pd.Timestamp("2019-12-01")
    train = series.loc[:origin]
    horizon = cfg["forecast"]["horizon"]

    clean_forecast = SarimaX(cfg).fit(train).forecast(horizon)

    # Write a corrupted copy of the driver CSV where everything after the origin is
    # replaced by absurd values, then point a copy of the config at it.
    raw = pd.read_csv(_raw_path(cfg))
    raw["date"] = pd.to_datetime(raw["date"])
    after = raw["date"] > origin
    assert after.sum() > 0, "test needs driver rows after the origin to corrupt"
    for col in cfg["exogenous"]["columns"]:
        raw.loc[after, col] = -999999.0

    corrupted_path = tmp_path / "exog_corrupted.csv"
    raw.to_csv(corrupted_path, index=False)

    poisoned_cfg = _with_exog_path(cfg, corrupted_path)
    poisoned_forecast = SarimaX(poisoned_cfg).fit(train).forecast(horizon)

    pd.testing.assert_series_equal(clean_forecast, poisoned_forecast)


def test_backtest_origin_never_reads_beyond_itself(cfg, series):
    """Across many origins, the driver matrix used never depends on later data.

    Truncating the driver history at the origin must leave the model's inputs
    unchanged, which is only true if it was never using anything past the origin.
    """
    horizon = cfg["forecast"]["horizon"]
    for origin in pd.date_range("2014-01-01", "2024-01-01", freq="24MS"):
        idx = pd.date_range(origin + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
        unrestricted = build_exog_matrix(cfg, idx, as_of=None)
        restricted = build_exog_matrix(cfg, idx, as_of=origin)
        pd.testing.assert_frame_equal(unrestricted, restricted)
