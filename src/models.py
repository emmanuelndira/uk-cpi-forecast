"""Forecasting models behind a single ``fit`` / ``forecast`` interface.

Five models, deliberately spanning the credibility spectrum:

* SeasonalNaiveDrift: the honest baseline any real model must beat.
* Sarima: classical seasonal ARIMA, interpretable and well understood.
* Ets: Holt-Winters exponential smoothing, a second classical view.
* SarimaX: SARIMA plus lagged ONS drivers, testing whether exogenous information adds
  anything once seasonality is accounted for.
* GradientBoosting: a supervised ML learner on engineered lag features.

Each ``forecast(horizon)`` returns a Series indexed by future month-start dates.
Models that can express uncertainty also implement ``forecast_interval``, and the
gradient-boosting learner has a quantile variant used for the pinball loss comparison.
"""
from __future__ import annotations

import logging
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .exog import align_for_fit, build_exog_matrix, exog_training_window
from .features import feature_columns, make_supervised

logger = logging.getLogger(__name__)


def _future_index(series: pd.Series, horizon: int) -> pd.DatetimeIndex:
    start = series.index[-1] + pd.offsets.MonthBegin(1)
    return pd.date_range(start=start, periods=horizon, freq="MS")


class SeasonalNaiveDrift:
    """Forecast = value 12 months ago + a linear drift from the last year's trend."""

    name = "seasonal_naive"

    def __init__(self, drift: bool = True) -> None:
        self.drift = drift
        self.series: pd.Series | None = None

    def fit(self, series: pd.Series) -> SeasonalNaiveDrift:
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

    def __init__(
        self,
        order: Any,
        seasonal_order: Any,
        log_transform: bool = True,
    ) -> None:
        self.order = tuple(order)
        self.seasonal_order = tuple(seasonal_order)
        self.log = log_transform
        self.res: Any = None
        self.series: pd.Series | None = None

    def fit(self, series: pd.Series) -> Sarima:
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

    def _invert(self, arr: np.ndarray) -> np.ndarray:
        return np.exp(arr) if self.log else arr

    def forecast(self, horizon: int) -> pd.Series:
        fc = self.res.get_forecast(steps=horizon)
        mean = self._invert(fc.predicted_mean.to_numpy())
        return pd.Series(mean, index=_future_index(self.series, horizon), name="forecast")

    def forecast_interval(
        self, horizon: int, alpha: float = 0.05
    ) -> tuple[pd.Series, pd.Series, pd.Series]:
        """Mean forecast with a nominal ``1 - alpha`` prediction interval.

        Note that on the log scale the interval is symmetric, so after inverting the
        transform it is asymmetric on the index level, which is the correct behaviour
        for a strictly positive quantity.
        """
        fc = self.res.get_forecast(steps=horizon)
        idx = _future_index(self.series, horizon)
        mean = pd.Series(self._invert(fc.predicted_mean.to_numpy()), index=idx)
        ci = fc.conf_int(alpha=alpha)
        lower = pd.Series(self._invert(ci.iloc[:, 0].to_numpy()), index=idx)
        upper = pd.Series(self._invert(ci.iloc[:, 1].to_numpy()), index=idx)
        return mean, lower, upper


class Ets:
    """Holt-Winters exponential smoothing on the (optionally log) index.

    A useful second classical opinion because it reaches the same kind of forecast by
    a different route: SARIMA models the correlation structure of the differenced
    series, whereas exponential smoothing maintains explicit level, trend and seasonal
    components. The trend is damped, which stops a long horizon extrapolating the
    recent slope indefinitely.
    """

    name = "ets"

    def __init__(self, cfg: dict) -> None:
        p = cfg["models"]["ets"]
        self.trend = p["trend"]
        self.damped = bool(p["damped_trend"])
        self.seasonal = p["seasonal"]
        self.periods = int(p["seasonal_periods"])
        self.log = cfg["forecast"]["log_transform"]
        self.res: Any = None
        self.series: pd.Series | None = None

    def fit(self, series: pd.Series) -> Ets:
        self.series = series.astype(float)
        endog = np.log(self.series) if self.log else self.series
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.res = ExponentialSmoothing(
                endog,
                trend=self.trend,
                damped_trend=self.damped,
                seasonal=self.seasonal,
                seasonal_periods=self.periods,
                initialization_method="estimated",
            ).fit(optimized=True)
        return self

    def forecast(self, horizon: int) -> pd.Series:
        vals = self.res.forecast(horizon).to_numpy()
        if self.log:
            vals = np.exp(vals)
        return pd.Series(vals, index=_future_index(self.series, horizon), name="forecast")


class SarimaX:
    """SARIMA with lagged exogenous ONS drivers.

    The regressors are lagged by a full forecast horizon in ``src/exog.py``, so this
    model reads no value that postdates the forecast origin. If it fails to beat the
    univariate SARIMA that is a real result about how much the drivers add at a twelve
    month remove, not a bug to be tuned away.
    """

    name = "sarimax"

    def __init__(self, cfg: dict) -> None:
        m = cfg["models"]["sarima"]
        self.cfg = cfg
        self.order = tuple(m["order"])
        self.seasonal_order = tuple(m["seasonal_order"])
        self.log = cfg["forecast"]["log_transform"]
        self.res: Any = None
        self.series: pd.Series | None = None
        self.exog_cols: list[str] | None = None
        self.as_of: pd.Timestamp | None = None

    def fit(self, series: pd.Series) -> SarimaX:
        self.series = series.astype(float)
        # The last training month is the forecast origin. Nothing after it may be read.
        self.as_of = self.series.index[-1]
        full = build_exog_matrix(self.cfg, self.series.index, as_of=self.as_of)
        start = exog_training_window(self.cfg, self.series)
        y, x = align_for_fit(self.series, full, start=start)
        self.exog_cols = list(x.columns)
        self._fit_index = y.index
        endog = np.log(y) if self.log else y
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.res = SARIMAX(
                endog,
                exog=x,
                order=self.order,
                seasonal_order=self.seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False, maxiter=200)
        return self

    def _future_exog(self, horizon: int) -> pd.DataFrame:
        idx = _future_index(self.series, horizon)
        future = build_exog_matrix(self.cfg, idx, as_of=self.as_of)
        if future.isna().any().any():
            # Only possible if the driver CSV is staler than the lag allows for. Carry
            # the last observed value forward rather than inventing a trend.
            future = future.ffill().bfill()
        return future

    def forecast(self, horizon: int) -> pd.Series:
        idx = _future_index(self.series, horizon)
        fc = self.res.get_forecast(steps=horizon, exog=self._future_exog(horizon))
        mean = fc.predicted_mean.to_numpy()
        if self.log:
            mean = np.exp(mean)
        return pd.Series(mean, index=idx, name="forecast")

    def forecast_interval(
        self, horizon: int, alpha: float = 0.05
    ) -> tuple[pd.Series, pd.Series, pd.Series]:
        idx = _future_index(self.series, horizon)
        fc = self.res.get_forecast(steps=horizon, exog=self._future_exog(horizon))
        inv = np.exp if self.log else (lambda a: a)
        ci = fc.conf_int(alpha=alpha)
        return (
            pd.Series(inv(fc.predicted_mean.to_numpy()), index=idx),
            pd.Series(inv(ci.iloc[:, 0].to_numpy()), index=idx),
            pd.Series(inv(ci.iloc[:, 1].to_numpy()), index=idx),
        )


class GradientBoosting:
    """Gradient-boosted trees predicting the next month-on-month change, applied
    recursively to build a multi-month forecast."""

    name = "gradient_boosting"

    def __init__(self, cfg: dict, params: dict | None = None) -> None:
        self.cfg = cfg
        p = dict(cfg["models"]["gradient_boosting"])
        if params:
            p.update(params)
        self.params = p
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

    def fit(self, series: pd.Series) -> GradientBoosting:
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

    def feature_importance(self) -> pd.Series:
        """Impurity-based importance of each engineered feature, highest first."""
        if self.feat_cols is None:
            raise RuntimeError("Call fit before requesting feature importance.")
        return pd.Series(
            self.model.feature_importances_, index=self.feat_cols
        ).sort_values(ascending=False)


class QuantileGradientBoosting:
    """One gradient-boosting model per quantile, giving a full predictive distribution.

    Trained with the pinball (quantile) loss, so each sub-model learns a conditional
    quantile of the next month-on-month change rather than its mean. The recursive
    multi-step path is run along each quantile separately, which is a deliberately
    simple choice: it treats the quantile level as persistent across the horizon and
    therefore tends to widen intervals conservatively. Evaluated honestly against the
    same pinball loss in ``src/uncertainty.py``.
    """

    name = "gb_quantile"

    def __init__(self, cfg: dict, quantiles: list[float] | None = None) -> None:
        self.cfg = cfg
        self.quantiles = list(quantiles or cfg["uncertainty"]["quantiles"])
        p = cfg["models"]["gradient_boosting"]
        self.log = cfg["forecast"]["log_transform"]
        self._params = p
        self.models: dict[float, GradientBoostingRegressor] = {}
        self.series: pd.Series | None = None
        self.feat_cols: list[str] | None = None

    def fit(self, series: pd.Series) -> QuantileGradientBoosting:
        self.series = series.astype(float)
        design = make_supervised(self.series, self.cfg).dropna()
        self.feat_cols = feature_columns(design)
        x, y = design[self.feat_cols], design["y"]
        p = self._params
        for q in self.quantiles:
            model = GradientBoostingRegressor(
                loss="quantile",
                alpha=q,
                n_estimators=p["n_estimators"],
                learning_rate=p["learning_rate"],
                max_depth=p["max_depth"],
                subsample=p["subsample"],
                random_state=p["random_state"],
            )
            model.fit(x, y)
            self.models[q] = model
        return self

    def _path(self, model: GradientBoostingRegressor, horizon: int) -> list[float]:
        history = self.series.copy()
        out = []
        for _ in range(horizon):
            design = make_supervised(history, self.cfg)
            x_last = design.loc[[history.index[-1]], self.feat_cols]
            step = float(model.predict(x_last)[0])
            last_level = np.log(history.iloc[-1]) if self.log else history.iloc[-1]
            next_val = np.exp(last_level + step) if self.log else last_level + step
            history.loc[history.index[-1] + pd.offsets.MonthBegin(1)] = next_val
            out.append(next_val)
        return out

    def forecast_quantiles(self, horizon: int) -> pd.DataFrame:
        """Frame of index-level forecasts, one column per requested quantile."""
        idx = _future_index(self.series, horizon)
        data = {f"q{int(q * 100):02d}": self._path(m, horizon) for q, m in self.models.items()}
        out = pd.DataFrame(data, index=idx)
        # Recursive paths can cross at long horizons; enforce monotone quantiles.
        return pd.DataFrame(
            np.sort(out.to_numpy(), axis=1), index=out.index, columns=out.columns
        )

    def forecast(self, horizon: int) -> pd.Series:
        """Median path, so this model satisfies the same interface as the others."""
        q = self.forecast_quantiles(horizon)
        median_col = min(self.models, key=lambda x: abs(x - 0.5))
        return q[f"q{int(median_col * 100):02d}"].rename("forecast")


def build_models(cfg: dict) -> dict[str, Any]:
    """Instantiate all point-forecast models keyed by name."""
    m = cfg["models"]
    log = cfg["forecast"]["log_transform"]
    return {
        "seasonal_naive": SeasonalNaiveDrift(drift=m["seasonal_naive"]["drift"]),
        "sarima": Sarima(m["sarima"]["order"], m["sarima"]["seasonal_order"], log_transform=log),
        "ets": Ets(cfg),
        "sarimax": SarimaX(cfg),
        "gradient_boosting": GradientBoosting(cfg),
    }
