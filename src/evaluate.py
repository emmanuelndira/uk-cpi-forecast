"""Forecast accuracy metrics, on both the index level and the inflation rate."""
from __future__ import annotations

import numpy as np
import pandas as pd


def mae(actual, pred) -> float:
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(pred))))


def rmse(actual, pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(pred)) ** 2)))


def mape(actual, pred) -> float:
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    return float(np.mean(np.abs((actual - pred) / actual)) * 100.0)


def index_metrics(actual: pd.Series, pred: pd.Series) -> dict:
    """MAE / RMSE / MAPE on the index level, over the overlapping dates."""
    common = actual.index.intersection(pred.index)
    a, p = actual.loc[common], pred.loc[common]
    return {"mae": mae(a, p), "rmse": rmse(a, p), "mape": mape(a, p), "n": int(len(common))}


def yoy_rate_error(
    forecast_index: pd.Series, full_actual_index: pd.Series
) -> float:
    """Mean absolute error (percentage points) of the *year-on-year inflation rate*
    implied by a 12-month-ahead index forecast.

    For each forecast month t, predicted YoY = forecast[t] / actual[t-12] - 1, which
    is comparable to the outturn YoY once actual[t] is known. This is the number a
    monetary-policy reader actually cares about.
    """
    errs = []
    for date, fval in forecast_index.items():
        base_date = date - pd.offsets.MonthBegin(12)
        if base_date in full_actual_index.index and date in full_actual_index.index:
            pred_yoy = (fval / full_actual_index.loc[base_date] - 1.0) * 100.0
            true_yoy = (
                full_actual_index.loc[date] / full_actual_index.loc[base_date] - 1.0
            ) * 100.0
            errs.append(abs(pred_yoy - true_yoy))
    return float(np.mean(errs)) if errs else float("nan")
