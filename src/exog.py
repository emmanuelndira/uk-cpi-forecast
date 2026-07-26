"""Exogenous drivers for the SARIMAX model, aligned so the future can never leak.

The leakage problem
-------------------
A naive SARIMAX backtest is one of the easiest ways to produce a great looking result
that means nothing. If you forecast CPI for month T+12 while feeding the model the
unemployment rate actually observed in T+12, you have used information that did not
exist when the forecast was supposedly made. The model looks brilliant and would be
useless in production.

The fix used here
-----------------
Every regressor is shifted forward by ``lag_months``, which the config sets equal to
the forecast horizon of 12. The regressor attached to target month t is therefore the
driver value from month t minus 12. To forecast the twelve months T+1 through T+12
from an origin at T, the model needs driver values for T-11 through T, all of which
are known at T. No future value is ever read, at any horizon, by construction.

Choosing the lag this way trades statistical power for safety. A shorter lag would
likely carry more signal, but it would only be usable for the earliest horizons, and
the model would then need forecasts of its own drivers for the rest. Lagging by the
full horizon keeps a single specification honest across all twelve steps, and
``tests/test_exog_leakage.py`` proves the property mechanically rather than trusting
this docstring.

There is a second reason the twelve month lag is defensible on these particular
series: the labour market data are themselves published with a lag. The unemployment
rate for April 2026 was not available until well into June 2026, so even a
contemporaneous specification could not have used it in real time.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import pandas as pd

from . import PROJECT_ROOT

logger = logging.getLogger(__name__)


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


@lru_cache(maxsize=8)
def _read_exog(path: Path, columns: tuple[str, ...]) -> pd.DataFrame:
    """Read and clean the driver CSV once per path.

    The rolling-origin backtest refits SARIMAX at every origin, so without this cache
    the same small CSV is parsed dozens of times per run for no benefit.
    """
    df = pd.read_csv(path)

    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"Exogenous data missing columns: {sorted(missing)}")

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").set_index("date")
    df.index = pd.DatetimeIndex(df.index, name="date")
    out = df[list(columns)].astype(float).asfreq("MS")
    logger.info(
        "loaded %d exogenous rows (%s -> %s) for %s",
        len(out), out.index[0].date(), out.index[-1].date(), list(out.columns),
    )
    return out


def load_exog(cfg: dict, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """Load the committed ONS driver series as a monthly frame.

    Returns the raw, unlagged drivers on a continuous monthly index. Interior gaps are
    interpolated because the three series have slightly different publication lags at
    the end of the sample, but no value is ever extrapolated beyond the last real
    observation of each column.

    ``as_of`` truncates the frame to months at or before that date, and does so before
    the interpolation runs. That ordering matters. Interpolating first and truncating
    afterwards could fill a gap just below the cutoff using an observation from just
    above it, quietly pulling a future value into the training data. Truncating first
    makes that impossible whatever the shape of the underlying data.
    """
    ecfg = cfg["exogenous"]
    raw = _read_exog(_resolve(ecfg["raw_path"]), tuple(ecfg["columns"]))
    if as_of is not None:
        raw = raw.loc[raw.index <= pd.Timestamp(as_of)]
    # Interpolate only between observed points, never past the final observation.
    return raw.interpolate(method="time", limit_area="inside")


def lag_exog(exog: pd.DataFrame, lag_months: int) -> pd.DataFrame:
    """Shift every driver forward by ``lag_months``.

    After the shift, the row labelled month t holds the driver values observed at
    month t minus ``lag_months``. This is the single operation that makes the
    exogenous backtest leakage free.
    """
    if lag_months < 1:
        raise ValueError("lag_months must be at least 1 to avoid using contemporaneous data.")
    lagged = exog.shift(lag_months)
    lagged.columns = [f"{c}_lag{lag_months}" for c in exog.columns]
    return lagged


def build_exog_matrix(
    cfg: dict, index: pd.DatetimeIndex, as_of: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Lagged driver matrix reindexed onto ``index``, ready to hand to SARIMAX.

    ``index`` may extend past the end of the driver data, which is exactly what
    happens when forecasting forward. Because the drivers are lagged by a full
    horizon, the values needed for those future months are historical and present.

    Pass ``as_of`` (the forecast origin) to hard-limit the model to information that
    existed at that moment. With a lag of twelve months and a horizon of twelve, every
    value the model needs still resolves, so the truncation costs nothing and removes
    any way for a future observation to reach the model.
    """
    ecfg = cfg["exogenous"]
    raw = load_exog(cfg, as_of=as_of)

    # Shifting only moves values within the frame's own index, so the frame must first
    # span the target months. Union the driver index with the requested one and refill
    # it to a continuous monthly frequency, otherwise a positional shift would not
    # correspond to a shift in months.
    span = raw.index.union(pd.DatetimeIndex(index))
    continuous = pd.date_range(span.min(), span.max(), freq="MS")
    lagged = lag_exog(raw.reindex(continuous), ecfg["lag_months"])
    return lagged.reindex(index)


def exog_training_window(cfg: dict, series: pd.Series) -> pd.Timestamp:
    """Earliest date at which a full set of lagged drivers is available.

    The binding constraint is the average weekly earnings series, which starts in
    March 2001; after a twelve month lag it first supports a target month in 2002.
    """
    configured = pd.Timestamp(cfg["exogenous"]["min_train_start"])
    return max(configured, series.index[0])


def align_for_fit(
    series: pd.Series, exog: pd.DataFrame, start: pd.Timestamp | None = None
) -> tuple[pd.Series, pd.DataFrame]:
    """Trim endogenous and exogenous data to their common, fully observed span."""
    frame = exog.reindex(series.index)
    usable = frame.dropna().index
    if start is not None:
        usable = usable[usable >= start]
    if len(usable) == 0:
        raise ValueError("No overlapping rows between the series and its exogenous drivers.")
    return series.loc[usable], frame.loc[usable]
