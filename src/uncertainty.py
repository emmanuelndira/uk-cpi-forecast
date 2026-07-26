"""Uncertainty quantification: is the stated confidence actually earned?

A forecast without a trustworthy interval is half a forecast. A model that reports a
95% interval is making a testable claim, namely that 95% of outturns will fall inside
it. This module tests that claim rather than assuming it, and then offers two ways to
do better when the claim fails.

Three things happen here:

1. Calibration. Empirical coverage of the nominal 95% intervals is measured on the
   rolling-origin backtest, overall and separately by forecast horizon. Coverage well
   below nominal means the model is overconfident, which is the more dangerous
   direction for a policy relevant statistic.

2. Conformal intervals. Split conformal calibration replaces the Gaussian assumption
   with the empirical distribution of past out-of-sample errors at the same horizon.
   It needs no distributional assumption at all, only that recent errors resemble
   future ones. This matters here because the SARIMA residuals fail a normality test
   decisively, so the theoretical intervals rest on an assumption the data rejects.

3. Pinball loss. The proper scoring rule for quantile forecasts. It rewards a model
   for putting its quantiles in the right place rather than merely covering, which
   stops a forecaster gaming coverage by reporting absurdly wide intervals.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def pinball_loss(actual: np.ndarray | pd.Series, pred: np.ndarray | pd.Series, q: float) -> float:
    """Pinball (quantile) loss at level ``q``.

    Under-prediction is penalised by ``q`` per unit and over-prediction by ``1 - q``.
    Minimising it in expectation is achieved exactly at the true ``q``-th quantile,
    which is what makes it a proper scoring rule for quantile forecasts.
    """
    a = np.asarray(actual, dtype=float)
    p = np.asarray(pred, dtype=float)
    diff = a - p
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def interval_coverage(records: pd.DataFrame, nominal: float = 0.95) -> dict[str, Any]:
    """Empirical coverage of model prediction intervals from the backtest table.

    Reports, per model, the fraction of outturns that fell inside the stated interval,
    the mean interval width, and the same coverage broken down by horizon. Width is
    reported alongside coverage on purpose: an interval can always be made to cover by
    being uselessly wide, so the two numbers only mean something together.
    """
    out: dict[str, Any] = {}
    have_intervals = records.dropna(subset=["lower", "upper"])
    for name, grp in have_intervals.groupby("model", sort=False):
        inside = (grp["actual"] >= grp["lower"]) & (grp["actual"] <= grp["upper"])
        by_h = {
            int(h): {
                "coverage": float(
                    ((g["actual"] >= g["lower"]) & (g["actual"] <= g["upper"])).mean()
                ),
                "n": int(len(g)),
                "mean_width": float((g["upper"] - g["lower"]).mean()),
            }
            for h, g in grp.groupby("horizon")
        }
        out[name] = {
            "nominal": nominal,
            "empirical_coverage": float(inside.mean()),
            "n": int(len(grp)),
            "mean_width": float((grp["upper"] - grp["lower"]).mean()),
            "coverage_by_horizon": by_h,
            "verdict": _coverage_verdict(float(inside.mean()), nominal, int(len(grp))),
        }
        logger.info(
            "coverage %-16s nominal=%.0f%% empirical=%.1f%% (n=%d, mean width=%.2f)",
            name, nominal * 100, inside.mean() * 100, len(grp),
            (grp["upper"] - grp["lower"]).mean(),
        )
    return out


def _coverage_verdict(empirical: float, nominal: float, n: int) -> str:
    """Judge coverage against sampling noise rather than against the point estimate.

    With a few hundred overlapping forecasts, an empirical coverage a couple of points
    off nominal is not evidence of anything. The standard error below treats the
    indicator as binomial, which understates uncertainty because rolling-origin
    forecasts overlap, so this is a deliberately forgiving test.
    """
    if n == 0:
        return "no interval forecasts available"
    se = np.sqrt(nominal * (1 - nominal) / n)
    z = (empirical - nominal) / se if se > 0 else 0.0
    if z < -2:
        return "overconfident (intervals too narrow)"
    if z > 2:
        return "conservative (intervals wider than needed)"
    return "well calibrated (within sampling noise of nominal)"


def conformal_intervals(
    records: pd.DataFrame,
    model: str,
    alpha: float = 0.05,
    calibration_origins: int | None = None,
) -> pd.DataFrame:
    """Split-conformal interval half-widths per horizon, from past backtest errors.

    For each horizon h we take the absolute errors that model made at horizon h at
    earlier origins and use their empirical ``1 - alpha`` quantile as the half-width.
    The finite-sample correction ``ceil((n + 1)(1 - alpha)) / n`` is the standard
    conformal adjustment that gives the interval valid marginal coverage under
    exchangeability of the errors.

    The exchangeability assumption is the honest weak point. Forecast errors from a
    macro series are not exchangeable across a structural break, which is exactly why
    the calibration window is restricted to recent origins.
    """
    grp = records[records["model"] == model]
    if grp.empty:
        raise ValueError(f"No backtest records for model {model!r}.")

    rows = []
    for h, g in grp.groupby("horizon"):
        g = g.sort_values("origin")
        if calibration_origins is not None:
            g = g.tail(calibration_origins)
        errs = np.abs(g["actual"] - g["pred"]).to_numpy()
        n = len(errs)
        level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0) if n else 1.0
        rows.append({
            "horizon": int(h),
            "n_calibration": int(n),
            "half_width": float(np.quantile(errs, level)) if n else np.nan,
            "mean_abs_error": float(errs.mean()) if n else np.nan,
        })
    return pd.DataFrame(rows).set_index("horizon").sort_index()


def apply_conformal(
    mean: pd.Series, half_widths: pd.DataFrame
) -> tuple[pd.Series, pd.Series]:
    """Turn a point forecast into a conformal interval using per-horizon half-widths."""
    hw = half_widths["half_width"].reindex(range(1, len(mean) + 1)).ffill().to_numpy()
    lower = pd.Series(mean.to_numpy() - hw, index=mean.index)
    upper = pd.Series(mean.to_numpy() + hw, index=mean.index)
    return lower, upper


def evaluate_conformal(
    records: pd.DataFrame,
    model: str,
    alpha: float = 0.05,
    calibration_origins: int = 24,
) -> dict[str, Any]:
    """Honest out-of-sample test of the conformal intervals.

    Critically, the half-width applied at each origin is calibrated only on origins
    strictly before it. Calibrating on all origins and then scoring on the same
    origins would be circular, and would report near perfect coverage by construction.
    """
    grp = records[records["model"] == model].copy()
    if grp.empty:
        raise ValueError(f"No backtest records for model {model!r}.")

    origins = sorted(grp["origin"].unique())
    covered: list[bool] = []
    widths: list[float] = []
    by_h: dict[int, list[bool]] = {}

    for origin in origins:
        past = grp[grp["origin"] < origin]
        current = grp[grp["origin"] == origin]
        # Need a reasonable calibration sample before the intervals mean anything.
        if past["origin"].nunique() < 8:
            continue
        hw = conformal_intervals(past, model, alpha=alpha, calibration_origins=calibration_origins)
        for _, row in current.iterrows():
            h = int(row["horizon"])
            if h not in hw.index:
                continue
            half = hw.loc[h, "half_width"]
            inside = bool(abs(row["actual"] - row["pred"]) <= half)
            covered.append(inside)
            widths.append(float(2 * half))
            by_h.setdefault(h, []).append(inside)

    if not covered:
        return {"error": "insufficient origins for out-of-sample conformal evaluation"}

    empirical = float(np.mean(covered))
    logger.info(
        "conformal %-16s nominal=%.0f%% empirical=%.1f%% (n=%d, mean width=%.2f)",
        model, (1 - alpha) * 100, empirical * 100, len(covered), float(np.mean(widths)),
    )
    return {
        "model": model,
        "nominal": 1 - alpha,
        "empirical_coverage": empirical,
        "n": len(covered),
        "mean_width": float(np.mean(widths)),
        "calibration_origins": calibration_origins,
        "coverage_by_horizon": {
            int(h): {"coverage": float(np.mean(v)), "n": len(v)} for h, v in sorted(by_h.items())
        },
        "verdict": _coverage_verdict(empirical, 1 - alpha, len(covered)),
    }


def quantile_scores(quantile_records: pd.DataFrame, quantiles: list[float]) -> dict[str, Any]:
    """Pinball loss per quantile for the quantile learner, plus its interval coverage.

    The mean pinball loss across quantiles is the summary number, and is comparable
    between any two models that emit the same quantile levels.
    """
    if quantile_records.empty:
        return {"error": "no quantile records"}

    per_q = {}
    for q in quantiles:
        col = f"q{int(q * 100):02d}"
        if col not in quantile_records.columns:
            continue
        per_q[f"{q:.2f}"] = pinball_loss(quantile_records["actual"], quantile_records[col], q)

    out: dict[str, Any] = {
        "pinball_by_quantile": per_q,
        "mean_pinball": float(np.mean(list(per_q.values()))) if per_q else float("nan"),
        "n": int(len(quantile_records)),
    }

    lo_col, hi_col = "q05", "q95"
    if lo_col in quantile_records.columns and hi_col in quantile_records.columns:
        inside = (
            (quantile_records["actual"] >= quantile_records[lo_col])
            & (quantile_records["actual"] <= quantile_records[hi_col])
        )
        out["central_90_coverage"] = float(inside.mean())
        out["central_90_mean_width"] = float(
            (quantile_records[hi_col] - quantile_records[lo_col]).mean()
        )
        out["central_90_verdict"] = _coverage_verdict(float(inside.mean()), 0.90, int(len(inside)))
    return out


def gaussian_pinball(records: pd.DataFrame, model: str, quantiles: list[float]) -> dict[str, Any]:
    """Pinball loss for a Gaussian interval model, so it can be compared like for like.

    The SARIMA reports a mean and a 95% interval. Backing out the implied normal
    standard deviation from that interval lets us evaluate it with the same proper
    scoring rule as the quantile learner, which is the only fair way to rank them.
    """
    grp = records[records["model"] == model].dropna(subset=["lower", "upper"])
    if grp.empty:
        return {"error": f"no interval records for {model}"}

    from scipy.stats import norm

    # The stored interval is the nominal 95% one, so its width spans 2 * 1.96 sigma.
    sigma = (grp["upper"] - grp["lower"]).to_numpy() / (2 * norm.ppf(0.975))
    per_q = {}
    for q in quantiles:
        pred = grp["pred"].to_numpy() + norm.ppf(q) * sigma
        per_q[f"{q:.2f}"] = pinball_loss(grp["actual"].to_numpy(), pred, q)
    return {
        "model": model,
        "pinball_by_quantile": per_q,
        "mean_pinball": float(np.mean(list(per_q.values()))),
        "n": int(len(grp)),
    }
