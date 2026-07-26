"""Tests for calibration, conformal intervals and the pinball loss.

The pinball loss is checked against values worked out by hand, and the coverage and
conformal machinery is checked against synthetic data whose true coverage is known,
so a bug in the calibration story cannot hide behind plausible looking output.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.uncertainty import (
    apply_conformal,
    conformal_intervals,
    evaluate_conformal,
    interval_coverage,
    pinball_loss,
    quantile_scores,
)


def test_pinball_loss_matches_hand_calculation():
    """Under-prediction costs q per unit, over-prediction costs 1 - q per unit."""
    actual = np.array([10.0, 10.0])
    # First prediction is 2 low, second is 2 high.
    pred = np.array([8.0, 12.0])
    q = 0.9
    expected = ((q * 2.0) + ((1 - q) * 2.0)) / 2
    assert pinball_loss(actual, pred, q) == pytest.approx(expected)


def test_pinball_loss_is_minimised_at_the_true_quantile():
    """The defining property of a proper scoring rule for quantiles."""
    rng = np.random.default_rng(0)
    sample = rng.normal(size=20000)
    q = 0.75
    truth = np.quantile(sample, q)

    at_truth = pinball_loss(sample, np.full_like(sample, truth), q)
    for wrong in (truth - 0.3, truth + 0.3):
        assert pinball_loss(sample, np.full_like(sample, wrong), q) > at_truth


def test_pinball_at_median_is_half_the_absolute_error():
    actual = np.array([1.0, 5.0, 9.0])
    pred = np.array([2.0, 5.0, 4.0])
    expected = np.mean(np.abs(actual - pred)) / 2
    assert pinball_loss(actual, pred, 0.5) == pytest.approx(expected)


def _records(coverage_fraction: float, n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Synthetic backtest records whose interval coverage is known by construction."""
    rng = np.random.default_rng(seed)
    inside = rng.random(n) < coverage_fraction
    actual = np.full(n, 100.0)
    pred = np.full(n, 100.0)
    half = np.where(inside, 0.5, 0.1)
    actual = pred + np.where(inside, 0.25, 5.0)
    return pd.DataFrame({
        "model": "m",
        "origin": pd.date_range("2015-01-01", periods=n, freq="MS"),
        "target": pd.date_range("2016-01-01", periods=n, freq="MS"),
        "horizon": np.tile(np.arange(1, 13), n // 12 + 1)[:n],
        "actual": actual,
        "pred": pred,
        "lower": pred - half,
        "upper": pred + half,
    })


def test_interval_coverage_counts_correctly():
    """Coverage is the fraction of outturns inside the stated bounds."""
    df = _records(0.8, n=360, seed=1)
    result = interval_coverage(df, nominal=0.95)["m"]
    manual = float(((df["actual"] >= df["lower"]) & (df["actual"] <= df["upper"])).mean())
    assert result["empirical_coverage"] == pytest.approx(manual)
    assert result["n"] == len(df)
    assert result["mean_width"] == pytest.approx(float((df["upper"] - df["lower"]).mean()))


def test_coverage_verdict_detects_overconfidence():
    """A clearly narrow interval must be called overconfident, not waved through."""
    n = 600
    df = pd.DataFrame({
        "model": "m",
        "origin": pd.date_range("2000-01-01", periods=n, freq="MS"),
        "target": pd.date_range("2001-01-01", periods=n, freq="MS"),
        "horizon": np.tile(np.arange(1, 13), n // 12)[:n],
        "actual": 100.0 + np.tile([0.0, 3.0], n // 2),
        "pred": 100.0,
        "lower": 99.0,
        "upper": 101.0,
    })
    result = interval_coverage(df, nominal=0.95)["m"]
    assert result["empirical_coverage"] == pytest.approx(0.5)
    assert "overconfident" in result["verdict"]


def test_conformal_half_width_tracks_the_error_distribution():
    """The half-width should approximate the 1 - alpha quantile of absolute errors."""
    n = 200
    rng = np.random.default_rng(2)
    errs = rng.normal(scale=2.0, size=n)
    df = pd.DataFrame({
        "model": "m",
        "origin": pd.date_range("2000-01-01", periods=n, freq="MS"),
        "target": pd.date_range("2001-01-01", periods=n, freq="MS"),
        "horizon": 1,
        "actual": 100.0 + errs,
        "pred": 100.0,
        "lower": np.nan,
        "upper": np.nan,
    })
    hw = conformal_intervals(df, "m", alpha=0.05)
    expected = np.quantile(np.abs(errs), 0.95)
    assert hw.loc[1, "half_width"] == pytest.approx(expected, rel=0.1)


def test_conformal_intervals_widen_with_horizon():
    """Errors grow with horizon, so the calibrated half-widths must grow too."""
    rows = []
    rng = np.random.default_rng(3)
    for origin in pd.date_range("2005-01-01", periods=60, freq="MS"):
        for h in range(1, 13):
            rows.append({
                "model": "m", "origin": origin,
                "target": origin + pd.offsets.MonthBegin(h), "horizon": h,
                "actual": 100.0 + rng.normal(scale=0.4 * h), "pred": 100.0,
                "lower": np.nan, "upper": np.nan,
            })
    hw = conformal_intervals(pd.DataFrame(rows), "m", alpha=0.05)
    assert hw.loc[12, "half_width"] > hw.loc[1, "half_width"]


def test_apply_conformal_produces_symmetric_bounds():
    mean = pd.Series([100.0, 101.0, 102.0], index=pd.date_range("2026-01-01", periods=3, freq="MS"))
    hw = pd.DataFrame({"half_width": [1.0, 2.0, 3.0]}, index=pd.Index([1, 2, 3], name="horizon"))
    lo, hi = apply_conformal(mean, hw)
    assert list(lo) == [99.0, 99.0, 99.0]
    assert list(hi) == [101.0, 103.0, 105.0]


def test_evaluate_conformal_is_out_of_sample():
    """Calibration must use only origins strictly before the one being scored.

    If it did not, coverage would be near perfect by construction. Feeding in errors
    that jump partway through the sample should therefore still show a coverage
    shortfall rather than a suspiciously perfect result.
    """
    rows = []
    origins = pd.date_range("2005-01-01", periods=40, freq="3MS")
    rng = np.random.default_rng(4)
    for i, origin in enumerate(origins):
        scale = 0.5 if i < 25 else 6.0  # regime shift late in the sample
        for h in range(1, 13):
            rows.append({
                "model": "m", "origin": origin,
                "target": origin + pd.offsets.MonthBegin(h), "horizon": h,
                "actual": 100.0 + rng.normal(scale=scale), "pred": 100.0,
                "lower": np.nan, "upper": np.nan,
            })
    result = evaluate_conformal(pd.DataFrame(rows), "m", alpha=0.05, calibration_origins=10)
    assert 0.0 < result["empirical_coverage"] < 1.0
    assert result["empirical_coverage"] < 0.95


def test_quantile_scores_reports_every_quantile():
    n = 120
    idx = pd.date_range("2015-01-01", periods=n, freq="MS")
    df = pd.DataFrame({
        "model": "gb_quantile", "origin": idx, "target": idx,
        "horizon": np.tile(np.arange(1, 13), n // 12),
        "actual": 100.0,
        "q05": 98.0, "q25": 99.0, "q50": 100.0, "q75": 101.0, "q95": 102.0,
    })
    out = quantile_scores(df, [0.05, 0.25, 0.5, 0.75, 0.95])
    assert set(out["pinball_by_quantile"]) == {"0.05", "0.25", "0.50", "0.75", "0.95"}
    assert out["central_90_coverage"] == pytest.approx(1.0)
    assert out["mean_pinball"] > 0
