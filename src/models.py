"""Forecasting models behind a single ``fit`` / ``forecast`` interface.

Three models, deliberately spanning the credibility spectrum:

* SeasonalNaiveDrift - the honest baseline any real model must beat.
* Sarima            - classical seasonal ARIMA, interpretable and well understood.
* GradientBoosting  - a supervised ML learner on engineered lag features.

Each ``forecast(horizon)`` returns a Series indexed by future month-start dates.
SARIMA additionally exposes prediction intervals via ``forecast_interval``.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .features import feature_columns, make_supervised


def _future_index(series: pd.Series, horizon: int) -> pd.DatetimeIndex:
    start = series.index[-1] + pd.offsets.MonthBegin(1)
    return pd.date_range(start=start, periods=horizon, freq="MS")


class SeasonalNaiveDrift:
    """Forecast = value 12 months ago + a linear drift from the last year's trend."""

    name = "seasonal_naive"

    def __init__(self, drift: bool = True):
        self.drift = drift
        self.series: pd.Series | None = None

    def fit(self, series: pd.Series) -> "SeasonalNaiveDrift":
        self.series = series.astype(float)
        return self

    def forecast(self, horizon: int) -> pd.Series:
        y = self.series
        idx = _future_index(y, horizon)
        drift = (y.iloc[-1] - y.iloc[-13]) / 12.0 if self.drift and len(y) > 13 else 0.0
        vals = [y.iloc[-12 + h] + drift * (h + 1) for h in range(horizon)]
        return pd.Series(vals, index=idx, name="forecast")


class Sarima:
    """Seasonal ARIMA on the (optionally log) index level."""

    name = "sarima"

    def __init__(self, order, seasonal_order, log_transform: bool = True):
        self.order = tuple(order)
        self.seasonal_order = tuple(seasonal_order)
        self.log = log_transform
        self.res = None
        self.series: pd.Series | None = None

    def fit(self, series: pd.Series) -> "Sarima":
        self.series = series.astype(float)
        endog = np.log(self.series) if self.log else self.series
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SARIMAX(
                endog,
                order=self.order,
                seasonal_order=self.seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            self.res = model.fit(disp=False, maxiter=200)
        return self

    def _invert(self, arr):
        return np.exp(arr) if self.log else arr

    def forecast(self, horizon: int) -> pd.Series:
        fc = self.res.get_forecast(steps=horizon)
        mean = self._invert(fc.predicted_mean.to_numpy())
        return pd.Series(mean, index=_future_index(self.series, horizon), name="forecast")

    def forecast_interval(self, horizon: int, alpha: float = 0.05):
        fc = self.res.get_forecast(steps=horizon)
        idx = _future_index(self.series, horizon)
        mean = pd.Series(self._invert(fc.predicted_mean.to_numpy()), index=idx)
        ci = fc.conf_int(alpha=alpha)
        lower = pd.Series(self._invert(ci.iloc[:, 0].to_numpy()), index=idx)
        upper = pd.Series(self._invert(ci.iloc[:, 1].to_numpy()), index=idx)
        return mean, lower, upper


class GradientBoosting:
    """Gradient-boosted trees predicting the next month-on-month change, applied
    recursively to build a multi-month forecast."""

    name = "gradient_boosting"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        p = cfg["models"]["gradient_boosting"]
        self.log = cfg["forecast"]["log_transform"]
        self.model = GradientBoostingRegressor(
            n_estimators=p["n_estimators"],
            learning_rate=p["learning_rate"],
            max_depth=p["max_depth"],
            subsample=p["subsample"],
            random_state=p["random_state"],
        )
        self.series: pd.Series | None = None
        self.feat_cols: list[str] | None = None

    def fit(self, series: pd.Series) -> "GradientBoosting":
        self.series = series.astype(float)
        design = make_supervised(self.series, self.cfg).dropna()
        self.feat_cols = feature_columns(design)
        self.model.fit(design[self.feat_cols], design["y"])
        return self

    def forecast(self, horizon: int) -> pd.Series:
        history = self.series.copy()
        idx = _future_index(self.series, horizon)
        preds = []
        for _ in range(horizon):
            design = make_supervised(history, self.cfg)
            x_last = design.loc[[history.index[-1]], self.feat_cols]
            step = float(self.model.predict(x_last)[0])  # predicted change in (log) level
            last_level = np.log(history.iloc[-1]) if self.log else history.iloc[-1]
            next_level = last_level + step
            next_val = np.exp(next_level) if self.log else next_level
            next_date = history.index[-1] + pd.offsets.MonthBegin(1)
            history.loc[next_date] = next_val
            preds.append(next_val)
        return pd.Series(preds, index=idx, name="forecast")


def build_models(cfg: dict) -> dict:
    """Instantiate all configured models keyed by name."""
    m = cfg["models"]
    log = cfg["forecast"]["log_transform"]
    return {
        "seasonal_naive": SeasonalNaiveDrift(drift=m["seasonal_naive"]["drift"]),
        "sarima": Sarima(m["sarima"]["order"], m["sarima"]["seasonal_order"], log_transform=log),
        "gradient_boosting": GradientBoosting(cfg),
    }
