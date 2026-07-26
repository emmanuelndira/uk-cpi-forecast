"""End-to-end orchestration.

The order is deliberate and mirrors how the analysis should be read: understand the
series first, let the diagnostics choose the specification, evaluate honestly out of
sample, then quantify how much the resulting uncertainty can be trusted.

    diagnose -> tune -> backtest -> calibrate -> fit -> forecast -> report
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import PROJECT_ROOT, load_config, plots
from .backtest import run_backtest
from .data import load_raw, write_processed
from .diagnostics import (
    correlation_structure,
    residual_diagnostics,
    sarima_residuals,
    seasonal_decomposition,
    select_sarima_order,
    stationarity_report,
)
from .exog import load_exog
from .models import Sarima, build_models
from .tuning import feature_importance, tune_gradient_boosting
from .uncertainty import (
    apply_conformal,
    conformal_intervals,
    evaluate_conformal,
    gaussian_pinball,
    interval_coverage,
    quantile_scores,
)

logger = logging.getLogger(__name__)

# Models shown in the illustrative forecast window. Three at most, so the chart stays
# readable and its palette stays inside the validated colour-vision separation limits.
WINDOW_MODELS = ("seasonal_naive", "sarima", "gradient_boosting")


def _metrics_dir(cfg: dict) -> Path:
    d = PROJECT_ROOT / cfg["output"]["metrics_dir"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def _to_jsonable(obj: Any) -> Any:
    """Make numpy and pandas scalars safe for json.dump."""
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return str(obj.date())
    return obj


def _write_json(path: Path, payload: Any) -> None:
    with open(path, "w") as handle:
        json.dump(_to_jsonable(payload), handle, indent=2)


def run(config_path: str = "config/config.yaml", skip_tuning: bool = False) -> dict:
    cfg = load_config(config_path)
    horizon = cfg["forecast"]["horizon"]
    alpha = cfg["backtest"]["interval_alpha"]
    log_tf = cfg["forecast"]["log_transform"]
    mdir = _metrics_dir(cfg)

    # 1. Data
    series = load_raw(cfg)
    write_processed(series, cfg)
    logger.info(
        "loaded %d months: %s -> %s",
        len(series), series.index[0].date(), series.index[-1].date(),
    )

    # 2. Diagnostics. These decide the specification rather than describing it after
    #    the fact, so they run before anything is fitted in anger.
    logger.info("running stationarity and correlation diagnostics")
    stationarity = stationarity_report(series, log_transform=log_tf)
    level = np.log(series) if log_tf else series.astype(float)
    differenced = level.diff().diff(12)
    corr = correlation_structure(differenced, nlags=cfg["diagnostics"]["acf_lags"])
    decomp = seasonal_decomposition(series, log_transform=log_tf)

    osearch = cfg["diagnostics"]["order_search"]
    order_selection = select_sarima_order(
        series,
        d=stationarity["implied_d"],
        seasonal_d=stationarity["implied_D"],
        max_p=osearch["max_p"],
        max_q=osearch["max_q"],
        max_seasonal_p=osearch["max_seasonal_p"],
        max_seasonal_q=osearch["max_seasonal_q"],
        log_transform=log_tf,
        criterion=osearch["criterion"],
    )

    # 3. Residual adequacy of the configured specification.
    sarima_full = Sarima(
        cfg["models"]["sarima"]["order"],
        cfg["models"]["sarima"]["seasonal_order"],
        log_transform=log_tf,
    ).fit(series)
    resid = sarima_residuals(sarima_full.res)
    resid_diag = residual_diagnostics(resid, lags=tuple(cfg["diagnostics"]["ljung_box_lags"]))

    _write_json(mdir / "diagnostics.json", {
        "configured_order": cfg["models"]["sarima"]["order"],
        "configured_seasonal_order": cfg["models"]["sarima"]["seasonal_order"],
        "stationarity": stationarity,
        "order_selection": order_selection,
        "residuals": resid_diag,
        "significant_acf_lags": corr["significant_acf_lags"],
        "significant_pacf_lags": corr["significant_pacf_lags"],
    })

    # 4. Hyperparameter search for the ML learner, under forward-chaining CV.
    tuning: dict[str, Any] = {}
    if not skip_tuning:
        logger.info("tuning gradient boosting under time-series cross-validation")
        tuning = tune_gradient_boosting(series, cfg)
        _write_json(mdir / "tuning.json", tuning)

    importance = feature_importance(series, cfg)
    importance.to_csv(mdir / "feature_importance.csv", index=False)

    # 5. Rolling-origin backtest. Everything downstream reads its record table.
    logger.info("running rolling-origin backtest")
    bt = run_backtest(series, cfg)
    for name, s in bt.summary["models"].items():
        logger.info(
            "  %-18s index MAE=%.3f  YoY MAE=%.2fpp  vs baseline=%+.1f%%",
            name, s["index_mae"], s["yoy_rate_mae_pp"], s["index_mae_improvement_pct"],
        )
    bt.records.to_csv(mdir / "backtest_records.csv", index=False)

    # 6. Uncertainty. Is the stated 95% actually 95%?
    coverage = interval_coverage(bt.records, nominal=1 - alpha)
    conformal_eval = evaluate_conformal(
        bt.records, "sarima", alpha=alpha,
        calibration_origins=cfg["uncertainty"]["conformal_calibration_origins"],
    )
    quantiles = cfg["uncertainty"]["quantiles"]
    qscores = quantile_scores(bt.quantiles, quantiles)
    gscores = gaussian_pinball(bt.records, "sarima", quantiles)
    if not bt.quantiles.empty:
        bt.quantiles.to_csv(mdir / "backtest_quantiles.csv", index=False)

    _write_json(mdir / "uncertainty.json", {
        "nominal": 1 - alpha,
        "model_interval_coverage": coverage,
        "conformal": conformal_eval,
        "pinball_quantile_gb": qscores,
        "pinball_sarima_gaussian": gscores,
    })

    # 7. Illustrative window and final forward forecast.
    demo_origin = pd.Timestamp("2023-06-01")
    demo_fc = {}
    for name, model in build_models(cfg).items():
        if name not in WINDOW_MODELS:
            continue
        try:
            demo_fc[name] = model.fit(series.loc[:demo_origin]).forecast(horizon)
        except Exception as exc:
            logger.warning("demo forecast failed for %s: %s", name, exc)

    forward: dict[str, pd.Series] = {}
    fitted = build_models(cfg)
    for name, model in fitted.items():
        try:
            forward[name] = model.fit(series).forecast(horizon)
        except Exception as exc:
            logger.warning("forward forecast failed for %s: %s", name, exc)
    sarima_mean, sarima_lo, sarima_hi = fitted["sarima"].forecast_interval(horizon, alpha=alpha)

    # Conformal band for the forward forecast, calibrated on the full backtest history.
    half_widths = conformal_intervals(
        bt.records, "sarima", alpha=alpha,
        calibration_origins=cfg["uncertainty"]["conformal_calibration_origins"],
    )
    conf_lo, conf_hi = apply_conformal(sarima_mean, half_widths)

    # 8. Figures
    exog = load_exog(cfg)
    figs = {
        "series_overview": plots.plot_series_overview(series, cfg),
        "backtest_window": plots.plot_backtest_window(series, demo_fc, demo_origin, cfg),
        "model_comparison": plots.plot_model_comparison(bt.summary["models"], cfg),
        "forward_forecast": plots.plot_forward_forecast(
            series, sarima_mean, sarima_lo, sarima_hi, cfg, conformal=(conf_lo, conf_hi)
        ),
        "decomposition": plots.plot_decomposition(decomp, cfg),
        "acf_pacf": plots.plot_acf_pacf(
            corr, cfg, title_suffix="of the doubly differenced log CPI index"
        ),
        "residuals": plots.plot_residual_diagnostics(resid, resid_diag, cfg),
        "calibration": plots.plot_calibration(
            coverage.get("sarima", {}), conformal_eval, cfg, nominal=1 - alpha
        ),
        "feature_importance": plots.plot_feature_importance(importance, cfg),
        "exog_drivers": plots.plot_exog_drivers(series, exog, cfg),
    }

    # 9. Persist metrics and the forward forecast
    _write_json(mdir / "backtest_metrics.json", bt.summary)

    forward_df = pd.DataFrame(forward)
    forward_df["sarima_lower_95"] = sarima_lo
    forward_df["sarima_upper_95"] = sarima_hi
    forward_df["sarima_conformal_lower_95"] = conf_lo
    forward_df["sarima_conformal_upper_95"] = conf_hi
    base = series.reindex(forward_df.index - pd.offsets.MonthBegin(12))
    forward_df["implied_yoy_sarima_pct"] = (
        forward_df["sarima"].to_numpy() / base.to_numpy() - 1.0
    ) * 100.0
    forward_df.index.name = "date"
    forward_df.to_csv(mdir / "forward_forecast.csv")

    return {
        "backtest": bt.summary,
        "records": bt.records,
        "diagnostics": {
            "stationarity": stationarity,
            "order_selection": order_selection,
            "residuals": resid_diag,
            "correlation": corr,
        },
        "uncertainty": {
            "coverage": coverage,
            "conformal": conformal_eval,
            "pinball_quantile_gb": qscores,
            "pinball_sarima_gaussian": gscores,
        },
        "tuning": tuning,
        "feature_importance": importance,
        "forward": forward_df,
        "figures": figs,
        "metrics_dir": str(mdir),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run()
