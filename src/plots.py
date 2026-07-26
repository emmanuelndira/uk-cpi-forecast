"""Figures: series overview, a backtest window, model comparison, forward forecast."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import PROJECT_ROOT

plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3})


def _path(cfg: dict, name: str) -> Path:
    d = PROJECT_ROOT / cfg["output"]["figures_dir"]
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def plot_series_overview(series: pd.Series, cfg: dict) -> Path:
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(series.index, series.values, color="#0f4f3b", lw=1.4)
    ax.set_title(cfg["data"]["series_name"] + "  (ONS D7BT)")
    ax.set_ylabel("Index, 2015 = 100")
    ax.axvspan(pd.Timestamp("2021-06-01"), pd.Timestamp("2023-06-01"),
               color="#8fe3ae", alpha=0.35, label="2021-23 inflation surge")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    out = _path(cfg, "series_overview.png")
    fig.savefig(out); plt.close(fig)
    return out


def plot_backtest_window(series, forecasts: dict, origin, cfg) -> Path:
    fig, ax = plt.subplots(figsize=(9, 4))
    ctx = series.loc[origin - pd.offsets.MonthBegin(24): origin + pd.offsets.MonthBegin(cfg["backtest"]["horizon"])]
    ax.plot(ctx.index, ctx.values, color="black", lw=1.6, label="Actual")
    colors = {"seasonal_naive": "#b0b0b0", "sarima": "#d1495b", "gradient_boosting": "#2e7d32"}
    for name, fc in forecasts.items():
        ax.plot(fc.index, fc.values, "--", lw=1.6, color=colors.get(name), label=name)
    ax.axvline(origin, color="#555", ls=":", lw=1)
    ax.set_title(f"12-month-ahead forecast from origin {origin.date()}")
    ax.set_ylabel("Index, 2015 = 100")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = _path(cfg, "backtest_window.png")
    fig.savefig(out); plt.close(fig)
    return out


def plot_model_comparison(summary: dict, cfg: dict) -> Path:
    names = list(summary.keys())
    idx_mae = [summary[n]["index_mae"] for n in names]
    yoy_mae = [summary[n]["yoy_rate_mae_pp"] for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].bar(names, idx_mae, color="#0f4f3b")
    axes[0].set_title("Index MAE (lower is better)")
    axes[0].set_ylabel("index points")
    axes[1].bar(names, yoy_mae, color="#2e7d32")
    axes[1].set_title("YoY inflation-rate MAE")
    axes[1].set_ylabel("percentage points")
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    out = _path(cfg, "model_comparison.png")
    fig.savefig(out); plt.close(fig)
    return out


def plot_forward_forecast(series, mean, lower, upper, cfg) -> Path:
    fig, ax = plt.subplots(figsize=(9, 4))
    recent = series.loc[series.index[-1] - pd.offsets.MonthBegin(36):]
    ax.plot(recent.index, recent.values, color="#0f4f3b", lw=1.5, label="Actual")
    ax.plot(mean.index, mean.values, color="#d1495b", lw=1.8, label="SARIMA forecast")
    ax.fill_between(mean.index, lower.values, upper.values, color="#d1495b",
                    alpha=0.18, label="95% interval")
    ax.set_title("UK CPI index: next 12 months (SARIMA)")
    ax.set_ylabel("Index, 2015 = 100")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = _path(cfg, "forward_forecast.png")
    fig.savefig(out); plt.close(fig)
    return out
