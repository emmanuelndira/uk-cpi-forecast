"""Feature engineering for the supervised (gradient-boosting) forecaster.

The index is modelled in first-difference space (month-on-month change) so the
learner predicts increments rather than an ever-rising level it has never seen.
Lagged differences, rolling statistics and month dummies give it seasonality and
momentum without leaking the future.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_supervised(series: pd.Series, cfg: dict) -> pd.DataFrame:
    """Build a feature matrix for one-step-ahead prediction of the difference.

    Returns a frame whose target column ``y`` is the next month-on-month change
    in the (optionally log) index, alongside lag/rolling/seasonal features.
    """
    fcfg = cfg["features"]
    use_log = cfg["forecast"]["log_transform"]

    level = np.log(series) if use_log else series.astype(float)
    diff = level.diff()

    df = pd.DataFrame({"level": level, "diff": diff})

    for lag in fcfg["lags"]:
        df[f"diff_lag_{lag}"] = diff.shift(lag)
    for w in fcfg["rolling_windows"]:
        df[f"diff_rollmean_{w}"] = diff.shift(1).rolling(w).mean()
        df[f"diff_rollstd_{w}"] = diff.shift(1).rolling(w).std()

    if fcfg["add_month_dummies"]:
        months = df.index.month
        for m in range(2, 13):  # drop January as reference
            df[f"month_{m}"] = (months == m).astype(int)

    # Target is next month's change; align so row t predicts t+1.
    df["y"] = diff.shift(-1)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Columns used as model inputs (everything except target and raw helpers)."""
    return [c for c in df.columns if c not in {"y", "level", "diff"}]
