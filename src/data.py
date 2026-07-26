"""Load and validate the raw ONS CPI series into a clean monthly time series."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import PROJECT_ROOT


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_raw(cfg: dict) -> pd.Series:
    """Read the raw CSV and return a monthly-frequency Series indexed by date.

    Validation performed:
      * required columns present
      * dates parse and are strictly increasing
      * values are positive
      * the index is a continuous monthly range with no gaps
    """
    d = cfg["data"]
    df = pd.read_csv(_resolve(d["raw_path"]))

    missing = {d["date_col"], d["value_col"]} - set(df.columns)
    if missing:
        raise ValueError(f"Raw data missing columns: {sorted(missing)}")

    df[d["date_col"]] = pd.to_datetime(df[d["date_col"]])
    df = df.sort_values(d["date_col"]).reset_index(drop=True)

    if df[d["value_col"]].le(0).any():
        raise ValueError("CPI index contains non-positive values.")
    if df[d["date_col"]].duplicated().any():
        raise ValueError("Duplicate dates in raw data.")

    s = pd.Series(
        df[d["value_col"]].to_numpy(),
        index=pd.DatetimeIndex(df[d["date_col"]], name="date"),
        name=d["value_col"],
    ).asfreq("MS")

    if s.isna().any():
        gaps = s.index[s.isna()].tolist()
        raise ValueError(f"Gaps in monthly series at: {gaps[:5]} ...")
    return s


def write_processed(series: pd.Series, cfg: dict) -> Path:
    """Persist the validated series to the processed data folder."""
    out = _resolve(cfg["data"]["processed_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    series.to_frame().to_csv(out)
    return out


def yoy_rate(index: pd.Series) -> pd.Series:
    """12-month (year-on-year) percentage change of an index series."""
    return index.pct_change(12) * 100.0
