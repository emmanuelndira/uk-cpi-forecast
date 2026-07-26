"""Expanding-window, rolling-origin backtest.

At each origin we train only on data available up to that month, forecast the next
`horizon` months, and score against the eventual outturn. Stepping the origin
forward through history gives a distribution of out-of-sample errors rather than a
single lucky (or unlucky) train/test split. This is the honest way to evaluate a
forecaster and mirrors how ONS-style pipelines are validated.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluate import index_metrics, mae, rmse, mape, yoy_rate_error
from .models import build_models


def _origins(series: pd.Series, cfg: dict) -> list[pd.Timestamp]:
    bt = cfg["backtest"]
    start = pd.Timestamp(bt["initial_train_end"])
    step = bt["step_months"]
    horizon = bt["horizon"]
    dates = series.index[series.index >= start]
    # keep only origins that leave at least one month of actuals to score against
    last_scorable = series.index[-1]
    origins = [d for d in dates[::step] if d < last_scorable]
    return origins


def run_backtest(series: pd.Series, cfg: dict) -> dict:
    horizon = cfg["backtest"]["horizon"]
    origins = _origins(series, cfg)
    model_names = list(build_models(cfg).keys())

    # collect per-forecast records for level metrics, and per-origin yoy errors
    level_records = {m: {"actual": [], "pred": []} for m in model_names}
    yoy_errors = {m: [] for m in model_names}
    horizon_abs_err = {m: {h: [] for h in range(1, horizon + 1)} for m in model_names}

    for origin in origins:
        train = series.loc[:origin]
        models = build_models(cfg)  # fresh, unfitted models each origin
        for name, model in models.items():
            model.fit(train)
            fc = model.forecast(horizon)
            actual = series.reindex(fc.index).dropna()
            if actual.empty:
                continue
            common = actual.index
            pred = fc.loc[common]
            level_records[name]["actual"].extend(actual.tolist())
            level_records[name]["pred"].extend(pred.tolist())
            for h, date in enumerate(common, start=1):
                horizon_abs_err[name][h].append(abs(actual.loc[date] - pred.loc[date]))
            yoy_errors[name].append(yoy_rate_error(fc, series))

    summary = {}
    for name in model_names:
        a = level_records[name]["actual"]
        p = level_records[name]["pred"]
        by_h = {
            h: (float(np.mean(errs)) if errs else None)
            for h, errs in horizon_abs_err[name].items()
        }
        yoy_vals = [v for v in yoy_errors[name] if not np.isnan(v)]
        summary[name] = {
            "index_mae": mae(a, p),
            "index_rmse": rmse(a, p),
            "index_mape": mape(a, p),
            "yoy_rate_mae_pp": float(np.mean(yoy_vals)) if yoy_vals else float("nan"),
            "mae_by_horizon": by_h,
            "n_forecasts": len(a),
        }

    baseline = summary["seasonal_naive"]["index_mae"]
    for name in model_names:
        summary[name]["index_mae_improvement_pct"] = (
            (baseline - summary[name]["index_mae"]) / baseline * 100.0
        )

    return {
        "n_origins": len(origins),
        "first_origin": str(origins[0].date()) if origins else None,
        "last_origin": str(origins[-1].date()) if origins else None,
        "horizon": horizon,
        "models": summary,
    }
