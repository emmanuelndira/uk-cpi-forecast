"""Tests for the statistical diagnostics.

Where possible these check the tests against series whose answer is known by
construction, for example a pure random walk against white noise, rather than only
checking that a function returns without error.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import load_config
from src.data import load_raw
from src.diagnostics import (
    adf_test,
    correlation_structure,
    kpss_test,
    residual_diagnostics,
    sarima_residuals,
    seasonal_decomposition,
    select_sarima_order,
    stationarity_report,
)
from src.models import Sarima


def _white_noise(n: int = 300, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(
        rng.normal(size=n), index=pd.date_range("1990-01-01", periods=n, freq="MS")
    )


def _random_walk(n: int = 300, seed: int = 0) -> pd.Series:
    return _white_noise(n, seed).cumsum()


def test_adf_separates_stationary_from_unit_root():
    """ADF should reject its unit-root null on noise and fail to reject on a walk."""
    assert adf_test(_white_noise())["pvalue"] < 0.05
    assert adf_test(_random_walk())["pvalue"] > 0.05


def test_kpss_separates_stationary_from_unit_root():
    """KPSS nulls stationarity, so its verdicts are the mirror image of ADF."""
    assert kpss_test(_white_noise())["pvalue"] > 0.05
    assert kpss_test(_random_walk())["pvalue"] < 0.05


def test_stationarity_report_finds_the_real_cpi_differencing():
    """On the real series the two tests should agree that d = 1 and D = 1."""
    cfg = load_config()
    rep = stationarity_report(load_raw(cfg), log_transform=True)

    assert rep["transforms"]["level"]["verdict"].startswith("non stationary")
    assert rep["transforms"]["diff_1_seasonal_diff_12"]["verdict"].startswith("stationary")
    assert rep["implied_d"] == 1
    assert rep["implied_D"] == 1


def test_config_orders_match_the_stationarity_evidence():
    """The differencing in the config must be the differencing the tests imply.

    This is the guard that stops the config drifting away from its own justification.
    """
    cfg = load_config()
    rep = stationarity_report(load_raw(cfg), log_transform=True)
    assert cfg["models"]["sarima"]["order"][1] == rep["implied_d"]
    assert cfg["models"]["sarima"]["seasonal_order"][1] == rep["implied_D"]


def test_correlation_structure_recovers_a_known_ar1():
    """PACF of an AR(1) should spike at lag 1 and fall inside the band after it."""
    rng = np.random.default_rng(1)
    n, phi = 500, 0.7
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.normal()
    s = pd.Series(x, index=pd.date_range("1980-01-01", periods=n, freq="MS"))

    corr = correlation_structure(s, nlags=20)
    assert corr["pacf"][1] == pytest.approx(phi, abs=0.12)
    assert 1 in corr["significant_pacf_lags"]
    assert abs(corr["pacf"][5]) < corr["confint_95"]


def test_seasonal_decomposition_recovers_an_injected_cycle():
    """A known seasonal amplitude should show up in the seasonal component."""
    n = 240
    idx = pd.date_range("2000-01-01", periods=n, freq="MS")
    seasonal = 0.1 * np.sin(2 * np.pi * np.arange(n) / 12)
    s = pd.Series(np.exp(np.linspace(4.0, 5.0, n) + seasonal), index=idx)

    decomp = seasonal_decomposition(s, log_transform=True)
    assert set(decomp.columns) == {"observed", "trend", "seasonal", "resid"}
    # The recovered seasonal swing should be close to the injected peak-to-trough 0.2.
    swing = decomp["seasonal"].max() - decomp["seasonal"].min()
    assert swing == pytest.approx(0.2, abs=0.05)
    # The decomposition must add back up to the observed series.
    rebuilt = decomp["trend"] + decomp["seasonal"] + decomp["resid"]
    assert np.allclose(rebuilt.to_numpy(), decomp["observed"].to_numpy())


def test_residual_diagnostics_flags_autocorrelation():
    """Ljung-Box should pass on white noise and fail on an obviously correlated series."""
    clean = residual_diagnostics(_white_noise(400, seed=3))
    assert clean["ljung_box"][12]["passes_5pct"]
    assert clean["jarque_bera"]["normal_5pct"]

    correlated = residual_diagnostics(_random_walk(400, seed=3))
    assert not correlated["ljung_box"][12]["passes_5pct"]


def test_sarima_residuals_drop_the_diffuse_burn_in():
    """The burn-in helper must remove the initialisation transient.

    Without this the first residuals dwarf every real one and the sample kurtosis
    becomes meaningless, so the property is worth pinning down.
    """
    cfg = load_config()
    s = load_raw(cfg)
    fit = Sarima(
        cfg["models"]["sarima"]["order"],
        cfg["models"]["sarima"]["seasonal_order"],
        log_transform=True,
    ).fit(s)

    raw_resid = pd.Series(fit.res.resid)
    trimmed = sarima_residuals(fit.res)

    assert len(trimmed) < len(raw_resid)
    # The retained residuals are on a sane scale for a log index.
    assert trimmed.abs().max() < 0.5
    assert raw_resid.abs().max() > 1.0


def test_order_search_prefers_the_configured_specification():
    """The config's SARIMA order should be the one the search actually selects.

    If a future data refresh changes the answer, this test fails loudly rather than
    letting the README keep claiming a justification that no longer holds.
    """
    cfg = load_config()
    s = load_raw(cfg)
    osearch = cfg["diagnostics"]["order_search"]
    sel = select_sarima_order(
        s, d=1, seasonal_d=1,
        max_p=osearch["max_p"], max_q=osearch["max_q"],
        max_seasonal_p=osearch["max_seasonal_p"],
        max_seasonal_q=osearch["max_seasonal_q"],
        log_transform=True, criterion=osearch["criterion"],
    )
    assert sel["best_by_aic"]["order"] == list(cfg["models"]["sarima"]["order"])
    assert sel["best_by_aic"]["seasonal_order"] == list(
        cfg["models"]["sarima"]["seasonal_order"]
    )
