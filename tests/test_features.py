import numpy as np
import pandas as pd

from src import load_config
from src.features import feature_columns, make_supervised


def _toy_series(n=60):
    return pd.Series(
        100 + np.arange(n) * 0.5,
        index=pd.date_range("2015-01-01", periods=n, freq="MS"),
        name="cpi_index",
    )


def test_target_is_next_period_change():
    cfg = load_config()
    cfg["forecast"]["log_transform"] = False
    s = _toy_series()
    df = make_supervised(s, cfg)
    # y at time t must equal the change from t to t+1 (next-step target)
    for t in range(1, len(s) - 2):
        date = s.index[t]
        nxt = s.index[t + 1]
        expected = s.loc[nxt] - s.loc[date]
        assert np.isclose(df.loc[date, "y"], expected)


def test_features_have_no_future_leakage():
    cfg = load_config()
    s = _toy_series()
    df = make_supervised(s, cfg)
    cols = feature_columns(df)
    # every feature column is built from shifts of past diffs or static month dummies
    assert "y" not in cols
    assert "level" not in cols and "diff" not in cols
    # lag-1 feature at time t equals the diff at t-1 (strictly past)
    diff = (np.log(s) if cfg["forecast"]["log_transform"] else s).diff()
    for t in range(20, 30):
        date = s.index[t]
        assert np.isclose(df.loc[date, "diff_lag_1"], diff.iloc[t - 1])
