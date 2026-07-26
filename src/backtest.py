"""Expanding-window, rolling-origin backtest.

At each origin we train only on data available up to that month, forecast the next
`horizon` months, and score against the eventual outturn. Stepping the origin
forward through history gives a distribution of out-of-sample errors rather than a
single lucky (or unlucky) train/test split. This is the honest way to evaluate a
forecaster and mirrors how ONS-style pipelines are validated.

The engine records one tidy row per (model, origin, target month) rather than only
summary statistics. Everything downstream is then a computation over that table:
interval coverage, pinball loss, conformal calibration and the error-by-horizon
profile all read the same set of genuinely out-of-sample forecasts, so no result can
quietly come from a different evaluation than the headline numbers.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .evaluate import mae, mape, rmse, yoy_rate_error
from .models import QuantileGradientBoosting, build_models

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """Tidy backtest output.

    ``summary`` is JSON-serialisable and holds the headline metrics. ``records`` is
    the row-level table (model, origin, horizon, target date, actual, prediction, and
    interval bounds where the model provides them). ``quantiles`` holds the same shape
    of table for the quantile learner when it is run.
    """

    summary: dict = field(default_factory=dict)
    records: pd.DataFrame = field(default_factory=pd.DataFrame)
    quantiles: pd.DataFrame = field(default_factory=pd.DataFrame)


def _origins(series: pd.Series, cfg: dict) -> list[pd.Timestamp]:
    bt = cfg["backtest"]
    start = pd.Timestamp(bt["initial_train_end"])
    step = bt["step_months"]
    dates = series.index[series.index >= start]
    # keep only origins that leave at least one month of actuals to score against
    last_scorable = series.index[-1]
    return [d for d in dates[::step] if d < last_scorable]


def _forecast_with_interval(
    model: object, horizon: int, alpha: float
) -> tuple[pd.Series, pd.Series | None, pd.Series | None]:
    """Point forecast plus interval bounds when the model can express uncertainty."""
    if hasattr(model, "forecast_interval"):
        mean, lower, upper = model.forecast_interval(horizon, alpha=alpha)
        return mean, lower, upper
    return model.forecast(horizon), None, None


def run_backtest(series: pd.Series, cfg: dict, with_quantiles: bool = True) -> BacktestResult:
    """Roll the origin through history and score every model at every horizon."""
    horizon = cfg["backtest"]["horizon"]
    alpha = cfg["backtest"].get("interval_alpha", 0.05)
    origins = _origins(series, cfg)
    model_names = list(build_models(cfg).keys())
    logger.info(
        "backtest: %d origins, %d models, horizon %d",
        len(origins), len(model_names), horizon,
    )

    rows: list[dict] = []
    qrows: list[dict] = []
    yoy_errors: dict[str, list[float]] = {m: [] for m in model_names}

    for origin in origins:
        train = series.loc[:origin]
        for name, model in build_models(cfg).items():
            try:
                model.fit(train)
                fc, lo, hi = _forecast_with_interval(model, horizon, alpha)
            except Exception as exc:
                # One model failing at one origin must not abort the whole evaluation.
                logger.warning("%s failed at origin %s: %s", name, origin.date(), exc)
                continue
            actual = series.reindex(fc.index).dropna()
            if actual.empty:
                continue
            for h, date in enumerate(actual.index, start=1):
                rows.append({
                    "model": name,
                    "origin": origin,
                    "target": date,
                    "horizon": h,
                    "actual": float(actual.loc[date]),
                    "pred": float(fc.loc[date]),
                    "lower": float(lo.loc[date]) if lo is not None else np.nan,
                    "upper": float(hi.loc[date]) if hi is not None else np.nan,
                })
            yoy_errors[name].append(yoy_rate_error(fc, series))

        if with_quantiles:
            try:
                qmodel = QuantileGradientBoosting(cfg).fit(train)
                qfc = qmodel.forecast_quantiles(horizon)
                actual = series.reindex(qfc.index).dropna()
                for h, date in enumerate(actual.index, start=1):
                    row = {
                        "model": qmodel.name,
                        "origin": origin,
                        "target": date,
                        "horizon": h,
                        "actual": float(actual.loc[date]),
                    }
                    row.update({c: float(qfc.loc[date, c]) for c in qfc.columns})
                    qrows.append(row)
            except Exception as exc:
                logger.warning("quantile model failed at origin %s: %s", origin.date(), exc)

    records = pd.DataFrame(rows)
    quantiles = pd.DataFrame(qrows)
    summary = _summarise(records, yoy_errors, horizon)

    result = {
        "n_origins": len(origins),
        "first_origin": str(origins[0].date()) if origins else None,
        "last_origin": str(origins[-1].date()) if origins else None,
        "horizon": horizon,
        "interval_alpha": alpha,
        "models": summary,
    }
    return BacktestResult(summary=result, records=records, quantiles=quantiles)


def _summarise(records: pd.DataFrame, yoy_errors: dict[str, list[float]], horizon: int) -> dict:
    """Collapse the row-level table into per-model headline metrics."""
    summary: dict[str, dict] = {}
    if records.empty:
        return summary

    for name, grp in records.groupby("model", sort=False):
        by_h = {
            int(h): float(np.mean(np.abs(g["actual"] - g["pred"])))
            for h, g in grp.groupby("horizon")
        }
        yoy_vals = [v for v in yoy_errors.get(name, []) if not np.isnan(v)]
        summary[name] = {
            "index_mae": mae(grp["actual"], grp["pred"]),
            "index_rmse": rmse(grp["actual"], grp["pred"]),
            "index_mape": mape(grp["actual"], grp["pred"]),
            "yoy_rate_mae_pp": float(np.mean(yoy_vals)) if yoy_vals else float("nan"),
            "mae_by_horizon": {h: by_h.get(h) for h in range(1, horizon + 1)},
            "n_forecasts": int(len(grp)),
        }

    baseline = summary.get("seasonal_naive", {}).get("index_mae")
    for name in summary:
        summary[name]["index_mae_improvement_pct"] = (
            (baseline - summary[name]["index_mae"]) / baseline * 100.0
            if baseline else float("nan")
        )
    return summary
