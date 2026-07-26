"""Figures for the analysis.

A small, deliberate visual system rather than matplotlib defaults:

* Colour is assigned by the job it does. Where a chart compares magnitudes and the
  axis labels already say which model is which, colour would encode nothing new, so
  those charts use a single hue. Only charts where several series overlap spend
  categorical colour, and never more than three of them.
* The categorical trio was checked for colour-vision deficiency separation and for
  contrast against the chart surface rather than picked by eye. Line charts also vary
  dash pattern, so identity never rests on colour alone.
* Grid and axes are recessive, marks are thin, and values are labelled directly where
  a reader would otherwise have to trace back to an axis.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import PROJECT_ROOT  # noqa: E402

logger = logging.getLogger(__name__)

# Design tokens. Substituting these values restyles every figure.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#d7d6d2"
SERIES = ["#2a78d6", "#eb6834", "#4a3aa7"]  # blue, orange, violet
SINGLE = "#2a78d6"
BAND = "#2a78d6"
DASHES = [(None, None), (5, 2), (1.5, 1.5)]

plt.rcParams.update({
    "figure.dpi": 150,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK_SECONDARY,
    "axes.titlecolor": INK,
    "axes.titlesize": 11,
    "axes.titleweight": "medium",
    "axes.labelsize": 9,
    "axes.grid": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": GRID,
    "grid.alpha": 0.5,
    "grid.linewidth": 0.6,
    "xtick.color": INK_SECONDARY,
    "ytick.color": INK_SECONDARY,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "font.size": 9,
})

# Display names keep model identifiers out of the figures a reader sees.
LABELS = {
    "seasonal_naive": "Seasonal naive",
    "sarima": "SARIMA",
    "ets": "ETS (Holt-Winters)",
    "sarimax": "SARIMAX (lagged drivers)",
    "gradient_boosting": "Gradient boosting",
    "gb_quantile": "GB quantile",
}


def _label(name: str) -> str:
    return LABELS.get(name, name.replace("_", " "))


def _path(cfg: dict, name: str) -> Path:
    d = PROJECT_ROOT / cfg["output"]["figures_dir"]
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def _save(fig: plt.Figure, cfg: dict, name: str) -> Path:
    out = _path(cfg, name)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    logger.info("wrote figure %s", out.name)
    return out


def plot_series_overview(series: pd.Series, cfg: dict) -> Path:
    """The series itself, with the 2021 to 2023 surge marked for context."""
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(series.index, series.to_numpy(), color=SINGLE, lw=1.6)
    ax.axvspan(
        pd.Timestamp("2021-06-01"), pd.Timestamp("2023-06-01"),
        color=INK_SECONDARY, alpha=0.10, lw=0,
    )
    span = float(series.max() - series.min())
    ax.annotate(
        "2021 to 2023\ninflation surge",
        xy=(pd.Timestamp("2022-06-01"), float(series.min()) + 0.08 * span),
        ha="center", fontsize=8, color=INK_SECONDARY,
    )
    ax.set_title("UK CPI all items index, ONS series D7BT")
    ax.set_ylabel("Index, 2015 = 100")
    return _save(fig, cfg, "series_overview.png")


def plot_backtest_window(
    series: pd.Series, forecasts: dict[str, pd.Series], origin: pd.Timestamp, cfg: dict
) -> Path:
    """One 12-month forecast window, showing at most three models plus the outturn."""
    fig, ax = plt.subplots(figsize=(9, 3.8))
    horizon = cfg["backtest"]["horizon"]
    ctx = series.loc[
        origin - pd.offsets.MonthBegin(24): origin + pd.offsets.MonthBegin(horizon)
    ]
    ax.plot(ctx.index, ctx.to_numpy(), color=INK, lw=2.0, label="Actual", zorder=5)

    for i, (name, fc) in enumerate(list(forecasts.items())[:3]):
        ax.plot(
            fc.index, fc.to_numpy(), lw=2.0, color=SERIES[i],
            dashes=DASHES[i] if DASHES[i][0] else (None, None),
            label=_label(name), zorder=4 - i,
        )
    ax.axvline(origin, color=INK_SECONDARY, ls=":", lw=1)
    ax.annotate(
        "forecast origin", xy=(origin, ax.get_ylim()[1]),
        xytext=(4, -10), textcoords="offset points",
        fontsize=8, color=INK_SECONDARY,
    )
    ax.set_title(f"12-month-ahead forecast from origin {origin.date()}")
    ax.set_ylabel("Index, 2015 = 100")
    ax.legend(loc="upper left", ncol=2)
    return _save(fig, cfg, "backtest_window.png")


def plot_model_comparison(summary: dict[str, dict], cfg: dict) -> Path:
    """Backtest accuracy by model. Magnitude comparison, so a single hue with labels."""
    # Rank best to worst so the reader gets the ordering for free.
    names = sorted(summary, key=lambda n: summary[n]["index_mae"])
    labels = [_label(n) for n in names]
    idx_mae = [summary[n]["index_mae"] for n in names]
    yoy_mae = [summary[n]["yoy_rate_mae_pp"] for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    for ax, vals, title, unit in (
        (axes[0], idx_mae, "Index MAE", "index points"),
        (axes[1], yoy_mae, "Year-on-year inflation rate MAE", "percentage points"),
    ):
        bars = ax.barh(labels, vals, color=SINGLE, height=0.62, zorder=3)
        ax.invert_yaxis()
        ax.set_xlabel(unit)
        ax.set_title(f"{title} (lower is better)")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(vals) * 1.22)
        for bar, val in zip(bars, vals, strict=True):
            ax.annotate(
                f"{val:.2f}",
                xy=(bar.get_width(), bar.get_y() + bar.get_height() / 2),
                xytext=(4, 0), textcoords="offset points",
                va="center", fontsize=8, color=INK,
            )
    # The right panel shares the left panel's category labels, so repeating them
    # (or leaving orphaned tick marks behind) would only add noise.
    axes[1].set_yticks([])
    fig.suptitle(
        "Rolling-origin backtest accuracy", x=0.02, ha="left", fontsize=11, color=INK,
    )
    fig.tight_layout()
    return _save(fig, cfg, "model_comparison.png")


def plot_forward_forecast(
    series: pd.Series,
    mean: pd.Series,
    lower: pd.Series,
    upper: pd.Series,
    cfg: dict,
    conformal: tuple[pd.Series, pd.Series] | None = None,
) -> Path:
    """Forward forecast with the model interval and, where available, the conformal one."""
    fig, ax = plt.subplots(figsize=(9, 3.8))
    recent = series.loc[series.index[-1] - pd.offsets.MonthBegin(36):]
    ax.plot(recent.index, recent.to_numpy(), color=INK, lw=2.0, label="Actual")
    ax.plot(mean.index, mean.to_numpy(), color=SERIES[0], lw=2.0, label="SARIMA forecast")
    ax.fill_between(
        mean.index, lower.to_numpy(), upper.to_numpy(),
        color=SERIES[0], alpha=0.16, lw=0, label="95% model interval",
    )
    if conformal is not None:
        clo, chi = conformal
        ax.plot(clo.index, clo.to_numpy(), color=SERIES[1], lw=1.4, dashes=(5, 2),
                label="95% conformal interval")
        ax.plot(chi.index, chi.to_numpy(), color=SERIES[1], lw=1.4, dashes=(5, 2))
    ax.set_title("UK CPI index, next 12 months")
    ax.set_ylabel("Index, 2015 = 100")
    ax.legend(loc="upper left", ncol=2)
    return _save(fig, cfg, "forward_forecast.png")


def plot_decomposition(decomp: pd.DataFrame, cfg: dict) -> Path:
    """STL decomposition of the log index into trend, seasonal and remainder."""
    panels = [
        ("observed", "Observed (log index)"),
        ("trend", "Trend"),
        ("seasonal", "Seasonal"),
        ("resid", "Remainder"),
    ]
    fig, axes = plt.subplots(4, 1, figsize=(9, 7), sharex=True)
    for ax, (col, title) in zip(axes, panels, strict=True):
        ax.plot(decomp.index, decomp[col].to_numpy(), color=SINGLE, lw=1.2)
        ax.set_ylabel(title, fontsize=8)
        if col == "resid":
            ax.axhline(0, color=INK_SECONDARY, lw=0.8)
    axes[0].set_title("STL decomposition of the log CPI index")
    fig.tight_layout()
    return _save(fig, cfg, "diagnostics_decomposition.png")


def plot_acf_pacf(corr: dict[str, Any], cfg: dict, title_suffix: str = "") -> Path:
    """ACF and PACF of the doubly differenced log index, with 95% bands."""
    band = corr["confint_95"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for ax, key, title in (
        (axes[0], "acf", "Autocorrelation (ACF)"),
        (axes[1], "pacf", "Partial autocorrelation (PACF)"),
    ):
        vals = corr[key]
        lags = np.arange(len(vals))
        ax.axhspan(-band, band, color=INK_SECONDARY, alpha=0.12, lw=0)
        ax.vlines(lags[1:], 0, vals[1:], color=SINGLE, lw=2.0)
        ax.axhline(0, color=INK_SECONDARY, lw=0.8)
        # The seasonal lag is the one a reader should look at first.
        ax.axvline(12, color=SERIES[1], lw=1.0, dashes=(4, 2), zorder=1)
        ax.annotate("lag 12", xy=(12, ax.get_ylim()[1]), xytext=(3, -10),
                    textcoords="offset points", fontsize=8, color=SERIES[1])
        ax.set_title(title)
        ax.set_xlabel("Lag (months)")
    axes[0].set_ylabel("Correlation")
    fig.suptitle(
        f"Correlation structure {title_suffix}".strip(),
        x=0.02, ha="left", fontsize=11, color=INK,
    )
    fig.tight_layout()
    return _save(fig, cfg, "diagnostics_acf_pacf.png")


def plot_residual_diagnostics(resid: pd.Series, diag: dict[str, Any], cfg: dict) -> Path:
    """Residual series, distribution against a normal, a QQ plot, and Ljung-Box results."""
    from scipy import stats

    clean = pd.Series(resid).dropna()
    z = (clean - clean.mean()) / clean.std()

    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6))

    ax = axes[0, 0]
    ax.plot(clean.index, clean.to_numpy(), color=SINGLE, lw=0.9)
    ax.axhline(0, color=INK_SECONDARY, lw=0.8)
    for item in diag.get("largest_standardised", [])[:3]:
        d = pd.Timestamp(item["date"])
        if d in clean.index:
            ax.plot([d], [clean.loc[d]], "o", ms=5, color=SERIES[1], zorder=5)
            ax.annotate(d.strftime("%b %Y"), xy=(d, clean.loc[d]),
                        xytext=(4, 4), textcoords="offset points",
                        fontsize=7, color=SERIES[1])
    ax.set_title("Residuals over time")

    ax = axes[0, 1]
    ax.hist(z.to_numpy(), bins=40, density=True, color=SINGLE, alpha=0.75, zorder=3)
    xs = np.linspace(z.min(), z.max(), 200)
    ax.plot(xs, stats.norm.pdf(xs), color=SERIES[1], lw=1.8, label="Standard normal")
    jb = diag["jarque_bera"]
    ax.set_title(f"Distribution (Jarque-Bera p = {jb['pvalue']:.1e})")
    ax.legend()

    ax = axes[1, 0]
    stats.probplot(z.to_numpy(), dist="norm", plot=ax)
    ax.get_lines()[0].set(color=SINGLE, marker="o", ms=2.5, ls="none")
    ax.get_lines()[1].set(color=SERIES[1], lw=1.6)
    ax.set_title(f"Normal QQ plot (kurtosis {diag['kurtosis']:.1f})")
    ax.set_xlabel("Theoretical quantiles")
    ax.set_ylabel("Sample quantiles")

    ax = axes[1, 1]
    lb = diag["ljung_box"]
    lags = [str(k) for k in lb]
    pvals = [lb[k]["pvalue"] for k in lb]
    bars = ax.bar(lags, pvals, color=SINGLE, width=0.5, zorder=3)
    ax.axhline(0.05, color=SERIES[1], lw=1.4, dashes=(4, 2))
    ax.annotate("5% level", xy=(1.0, 0.05), xytext=(0, 5),
                textcoords="offset points", ha="right", fontsize=8, color=SERIES[1])
    for bar, val in zip(bars, pvals, strict=True):
        ax.annotate(f"{val:.3f}", xy=(bar.get_x() + bar.get_width() / 2, val),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8, color=INK)
    ax.set_ylim(0, max(max(pvals) * 1.3, 0.1))
    ax.set_title("Ljung-Box p-values (above 5% is good)")
    ax.set_xlabel("Lags tested")

    fig.suptitle("SARIMA residual diagnostics", x=0.02, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    return _save(fig, cfg, "diagnostics_residuals.png")


def plot_calibration(
    coverage: dict[str, Any], conformal: dict[str, Any], cfg: dict, nominal: float = 0.95
) -> Path:
    """Do the intervals deliver the coverage they promise, overall and by horizon?"""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9))

    ax = axes[0]
    by_h = coverage.get("coverage_by_horizon", {})
    horizons = sorted(by_h)
    gauss = [by_h[h]["coverage"] * 100 for h in horizons]
    ax.axhline(nominal * 100, color=INK_SECONDARY, lw=1.4, dashes=(4, 2), zorder=2)
    ax.annotate(f"nominal {nominal * 100:.0f}%", xy=(horizons[-1], nominal * 100),
                xytext=(0, 5), textcoords="offset points",
                ha="right", fontsize=8, color=INK_SECONDARY)
    ax.plot(horizons, gauss, "-o", ms=5, lw=2.0, color=SERIES[0], label="SARIMA (Gaussian)")

    cby = conformal.get("coverage_by_horizon", {})
    if cby:
        ch = sorted(cby)
        ax.plot([int(h) for h in ch], [cby[h]["coverage"] * 100 for h in ch],
                "-s", ms=5, lw=2.0, color=SERIES[1], dashes=(5, 2), label="Conformal")
    ax.set_xlabel("Forecast horizon (months)")
    ax.set_ylabel("Empirical coverage (%)")
    ax.set_title("Coverage by horizon")
    ax.set_ylim(0, 105)
    ax.legend(loc="lower left")

    ax = axes[1]
    labels, vals = ["Nominal"], [nominal * 100]
    labels.append("SARIMA\n(Gaussian)")
    vals.append(coverage.get("empirical_coverage", np.nan) * 100)
    if "empirical_coverage" in conformal:
        labels.append("Conformal")
        vals.append(conformal["empirical_coverage"] * 100)
    colors = [GRID] + SERIES[: len(vals) - 1]
    bars = ax.bar(labels, vals, color=colors, width=0.55, zorder=3)
    for bar, val in zip(bars, vals, strict=True):
        ax.annotate(f"{val:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, val),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8, color=INK)
    ax.axhline(nominal * 100, color=INK_SECONDARY, lw=1.0, dashes=(4, 2), zorder=4)
    ax.set_ylabel("Coverage of 95% interval (%)")
    ax.set_title("Overall calibration")
    ax.set_ylim(0, 108)
    ax.grid(axis="x", visible=False)

    fig.suptitle(
        "Are the prediction intervals honest?", x=0.02, ha="left", fontsize=11, color=INK,
    )
    fig.tight_layout()
    return _save(fig, cfg, "calibration.png")


def plot_feature_importance(importance: pd.DataFrame, cfg: dict, top_n: int = 12) -> Path:
    """Permutation importance of the engineered features, measured out of sample."""
    top = importance.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.barh(
        top["feature"], top["permutation_importance"],
        xerr=top["permutation_std"], color=SINGLE, height=0.62,
        error_kw={"ecolor": INK_SECONDARY, "elinewidth": 0.9, "capsize": 2}, zorder=3,
    )
    ax.set_xlabel("Increase in error when the feature is shuffled")
    ax.set_title("Gradient boosting: permutation feature importance (out of sample)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return _save(fig, cfg, "feature_importance.png")


def plot_exog_drivers(series: pd.Series, exog: pd.DataFrame, cfg: dict) -> Path:
    """The exogenous drivers as small multiples against CPI inflation.

    Small multiples rather than a twin axis. Overlaying series with different units on
    two y-scales lets the author manufacture any apparent relationship they like by
    choosing the scales, so this chart refuses that option.
    """
    yoy = series.pct_change(12) * 100.0
    panels = [("CPI inflation, year on year (%)", yoy)] + [
        (col.replace("_", " ").capitalize(), exog[col]) for col in exog.columns
    ]
    start = pd.Timestamp("2001-01-01")

    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 1.75 * len(panels)), sharex=True)
    for i, (ax, (title, data)) in enumerate(zip(axes, panels, strict=True)):
        d = data.loc[data.index >= start]
        ax.plot(d.index, d.to_numpy(), color=INK if i == 0 else SINGLE, lw=1.5)
        ax.set_ylabel(title, fontsize=8)
    axes[0].set_title("CPI inflation and the exogenous drivers (unlagged, from 2001)")
    fig.tight_layout()
    return _save(fig, cfg, "exog_drivers.png")
