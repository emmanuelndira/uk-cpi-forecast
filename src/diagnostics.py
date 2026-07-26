"""Statistical diagnostics that justify the model specification.

The point of this module is that the SARIMA orders in the config should be earned,
not asserted. It provides the evidence in three layers:

1. Stationarity. ADF and KPSS are run on the log index and on each candidate
   differencing scheme. The two tests have opposite null hypotheses (ADF nulls a
   unit root, KPSS nulls stationarity), so agreement between them is much stronger
   evidence than either alone.
2. Correlation structure. ACF and PACF of the differenced series suggest the
   plausible autoregressive and moving average orders, seasonal and non seasonal.
3. Residual adequacy. Once a model is fitted, Ljung-Box tests whether any
   autocorrelation is left in the residuals, and Jarque-Bera plus skew and kurtosis
   test the normality assumption that the prediction intervals rely on.

A small grid search over candidate orders then ranks specifications by AIC and BIC,
which turns the qualitative reading of the plots into a reproducible choice.
"""
from __future__ import annotations

import logging
import warnings
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import jarque_bera
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

logger = logging.getLogger(__name__)

SEASONAL_PERIOD = 12


def adf_test(series: pd.Series, regression: str = "c") -> dict[str, Any]:
    """Augmented Dickey-Fuller test. The null hypothesis is a unit root.

    A small p-value is evidence against a unit root, so it argues for stationarity.
    """
    clean = series.dropna()
    stat, pvalue, used_lag, nobs, crit, _ = adfuller(clean, regression=regression, autolag="AIC")
    return {
        "test": "ADF",
        "null": "unit root (non stationary)",
        "statistic": float(stat),
        "pvalue": float(pvalue),
        "used_lag": int(used_lag),
        "nobs": int(nobs),
        "critical_values": {k: float(v) for k, v in crit.items()},
        "reject_null_5pct": bool(pvalue < 0.05),
    }


def kpss_test(series: pd.Series, regression: str = "c") -> dict[str, Any]:
    """KPSS test. The null hypothesis is stationarity, the mirror image of ADF.

    A small p-value is evidence against stationarity.
    """
    clean = series.dropna()
    with warnings.catch_warnings():
        # statsmodels warns when the p-value is clipped at the edge of its table.
        warnings.simplefilter("ignore")
        stat, pvalue, lags, crit = kpss(clean, regression=regression, nlags="auto")
    return {
        "test": "KPSS",
        "null": "stationary",
        "statistic": float(stat),
        "pvalue": float(pvalue),
        "lags": int(lags),
        "critical_values": {k: float(v) for k, v in crit.items()},
        "reject_null_5pct": bool(pvalue < 0.05),
    }


def _verdict(adf: dict[str, Any], kpss_res: dict[str, Any]) -> str:
    """Combine the two tests into a plain reading of the evidence."""
    adf_stationary = adf["reject_null_5pct"]
    kpss_stationary = not kpss_res["reject_null_5pct"]
    if adf_stationary and kpss_stationary:
        return "stationary (both tests agree)"
    if not adf_stationary and not kpss_stationary:
        return "non stationary (both tests agree)"
    if adf_stationary and not kpss_stationary:
        return "ambiguous (ADF says stationary, KPSS disagrees)"
    return "ambiguous (KPSS says stationary, ADF disagrees)"


def stationarity_report(series: pd.Series, log_transform: bool = True) -> dict[str, Any]:
    """Run ADF and KPSS across the candidate differencing schemes.

    The four transforms considered are the level itself, one regular difference,
    one seasonal difference, and both together. Whichever transform the two tests
    agree is stationary determines the differencing orders d and D.
    """
    level = np.log(series) if log_transform else series.astype(float)
    transforms = {
        "level": level,
        "diff_1": level.diff(),
        "seasonal_diff_12": level.diff(SEASONAL_PERIOD),
        "diff_1_seasonal_diff_12": level.diff().diff(SEASONAL_PERIOD),
    }

    out: dict[str, Any] = {"log_transform": bool(log_transform), "transforms": {}}
    for name, transformed in transforms.items():
        # A trend regression is only appropriate for the undifferenced level.
        reg = "ct" if name == "level" else "c"
        adf = adf_test(transformed, regression=reg)
        kp = kpss_test(transformed, regression=reg)
        out["transforms"][name] = {
            "adf": adf,
            "kpss": kp,
            "verdict": _verdict(adf, kp),
        }
        logger.info(
            "stationarity %-24s ADF p=%.4f  KPSS p=%.4f  -> %s",
            name, adf["pvalue"], kp["pvalue"], out["transforms"][name]["verdict"],
        )

    agreed = [
        name for name, res in out["transforms"].items()
        if res["verdict"].startswith("stationary")
    ]
    out["stationary_transforms"] = agreed
    out["implied_d"] = 1 if "diff_1" in agreed or "diff_1_seasonal_diff_12" in agreed else 0
    out["implied_D"] = 1 if any("seasonal" in a for a in agreed) else 0
    return out


def correlation_structure(series: pd.Series, nlags: int = 36) -> dict[str, Any]:
    """ACF and PACF with approximate 95% confidence bands.

    Reading guide: a spike in the PACF at lag k with a decaying ACF suggests an AR(k)
    term; the mirror pattern suggests MA. A single spike at lag 12 in the ACF of the
    seasonally differenced series is the classic signature of a seasonal MA(1) term.
    """
    clean = series.dropna()
    nlags = min(nlags, len(clean) // 2 - 1)
    acf_vals = acf(clean, nlags=nlags, fft=True)
    pacf_vals = pacf(clean, nlags=nlags, method="ywm")
    band = 1.96 / np.sqrt(len(clean))
    return {
        "nlags": int(nlags),
        "nobs": int(len(clean)),
        "acf": acf_vals.tolist(),
        "pacf": pacf_vals.tolist(),
        "confint_95": float(band),
        "significant_acf_lags": [
            int(i) for i in range(1, nlags + 1) if abs(acf_vals[i]) > band
        ],
        "significant_pacf_lags": [
            int(i) for i in range(1, nlags + 1) if abs(pacf_vals[i]) > band
        ],
    }


def seasonal_decomposition(series: pd.Series, log_transform: bool = True) -> pd.DataFrame:
    """STL decomposition into trend, seasonal and remainder components.

    STL is preferred over the classical additive decomposition because it lets the
    seasonal pattern evolve slowly, which matters over a span as long as 1988 to 2026.
    """
    values = np.log(series) if log_transform else series.astype(float)
    result = STL(values, period=SEASONAL_PERIOD, robust=True).fit()
    return pd.DataFrame(
        {
            "observed": values,
            "trend": result.trend,
            "seasonal": result.seasonal,
            "resid": result.resid,
        },
        index=series.index,
    )


def sarima_residuals(res: Any) -> pd.Series:
    """Fitted SARIMA residuals with the state space burn-in period removed.

    This matters more than it looks. A SARIMAX fit starts from a diffuse prior, so the
    first residuals are not forecast errors at all, they are the filter finding its
    footing. On this series they reach 3.9 on a log scale against a settled standard
    deviation of 0.003, which is enough to drive the sample kurtosis into the hundreds
    and make every normality test meaningless. statsmodels already records how many
    observations it discards from the likelihood, so we reuse exactly that number
    rather than guessing a cutoff.
    """
    burn = int(getattr(res, "loglikelihood_burn", 0) or 0)
    return pd.Series(res.resid).iloc[burn:]


def residual_diagnostics(resid: pd.Series, lags: tuple[int, ...] = (12, 24)) -> dict[str, Any]:
    """Test fitted residuals for leftover autocorrelation and for normality.

    Ljung-Box nulls "no autocorrelation up to lag k". Failing to reject is the good
    outcome: it means the model has extracted the structure it claimed to. Jarque-Bera
    nulls normality, which underpins the prediction intervals reported downstream.
    """
    clean = pd.Series(resid).dropna()
    lb = acorr_ljungbox(clean, lags=list(lags), return_df=True)
    jb_stat, jb_p, skew, kurtosis = jarque_bera(clean)
    return {
        "nobs": int(len(clean)),
        "ljung_box": {
            int(lag): {
                "statistic": float(lb.loc[lag, "lb_stat"]),
                "pvalue": float(lb.loc[lag, "lb_pvalue"]),
                # Passing means we fail to reject "no autocorrelation".
                "passes_5pct": bool(lb.loc[lag, "lb_pvalue"] > 0.05),
            }
            for lag in lags
        },
        "jarque_bera": {
            "statistic": float(jb_stat),
            "pvalue": float(jb_p),
            "normal_5pct": bool(jb_p > 0.05),
        },
        "skew": float(skew),
        "kurtosis": float(kurtosis),
        "mean": float(clean.mean()),
        "std": float(clean.std()),
        "largest_standardised": _largest_standardised(clean),
    }


def _largest_standardised(resid: pd.Series, n: int = 5) -> list[dict[str, Any]]:
    """The n most extreme residuals, as standardised scores with their dates.

    Worth reporting rather than hiding: on this series the outliers line up with
    identifiable policy and price shocks, which tells a reader that the fat tails are
    real economics rather than a modelling mistake.
    """
    z = (resid - resid.mean()) / resid.std()
    top = z.reindex(z.abs().sort_values(ascending=False).index[:n])
    return [
        {"date": str(pd.Timestamp(d).date()), "z": float(v)}
        for d, v in top.items()
    ]


def select_sarima_order(
    series: pd.Series,
    d: int = 1,
    seasonal_d: int = 1,
    max_p: int = 2,
    max_q: int = 2,
    max_seasonal_p: int = 1,
    max_seasonal_q: int = 1,
    log_transform: bool = True,
    criterion: str = "aic",
) -> dict[str, Any]:
    """Grid search SARIMA orders, ranked by information criterion.

    The differencing orders d and D come from the stationarity tests rather than the
    search, which is the standard Box-Jenkins division of labour: decide differencing
    from unit root evidence, then choose the ARMA orders by fit quality penalised for
    complexity. AIC and BIC are both reported because BIC penalises parameters harder
    and so tends to pick the more parsimonious model.
    """
    from statsmodels.tsa.statespace.sarimax import (
        SARIMAX,  # local import, keeps import cost off the hot path
    )

    endog = np.log(series) if log_transform else series.astype(float)
    results: list[dict[str, Any]] = []

    for p in range(max_p + 1):
        for q in range(max_q + 1):
            for sp in range(max_seasonal_p + 1):
                for sq in range(max_seasonal_q + 1):
                    if p == 0 and q == 0 and sp == 0 and sq == 0:
                        continue
                    order = (p, d, q)
                    seasonal_order = (sp, seasonal_d, sq, SEASONAL_PERIOD)
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            res = SARIMAX(
                                endog,
                                order=order,
                                seasonal_order=seasonal_order,
                                enforce_stationarity=False,
                                enforce_invertibility=False,
                            ).fit(disp=False, maxiter=200)
                        if not np.isfinite(res.aic):
                            continue
                        results.append({
                            "order": list(order),
                            "seasonal_order": list(seasonal_order),
                            "aic": float(res.aic),
                            "bic": float(res.bic),
                            "n_params": int(len(res.params)),
                        })
                    except Exception as exc:  # a non converging spec is a result, not a crash
                        logger.debug("SARIMA%s%s failed to fit: %s", order, seasonal_order, exc)

    if not results:
        raise RuntimeError("No SARIMA specification converged during order selection.")

    results.sort(key=lambda r: r[criterion])
    best = results[0]
    by_bic = sorted(results, key=lambda r: r["bic"])[0]
    logger.info(
        "order selection: best by AIC = SARIMA%s%s (aic=%.2f), best by BIC = SARIMA%s%s (bic=%.2f)",
        tuple(best["order"]), tuple(best["seasonal_order"]), best["aic"],
        tuple(by_bic["order"]), tuple(by_bic["seasonal_order"]), by_bic["bic"],
    )
    return {
        "criterion": criterion,
        "d": d,
        "seasonal_d": seasonal_d,
        "n_candidates": len(results),
        "best_by_aic": min(results, key=lambda r: r["aic"]),
        "best_by_bic": by_bic,
        "ranking": results[:10],
    }
