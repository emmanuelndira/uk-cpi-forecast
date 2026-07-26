#!/usr/bin/env python3
"""Entry point: reproduce the entire analysis from the command line.

    python run.py                  # uses config/config.yaml
    python run.py --config x.yaml  # override the config
    python run.py --skip-tuning    # skip the hyperparameter search for a faster run
    python run.py --quiet          # warnings only

Everything the pipeline needs comes from the config and the committed raw CSVs, so a
fresh clone reproduces identical figures and metrics. Library code logs; this script
is the only place that prints, because it is the only part a person reads directly.
"""
from __future__ import annotations

import argparse
import logging

from src.pipeline import run

RULE = "=" * 78


def _configure_logging(quiet: bool) -> None:
    logging.basicConfig(
        level=logging.WARNING if quiet else logging.INFO,
        format="%(levelname)-7s %(name)s: %(message)s",
    )


def _print_summary(result: dict) -> None:
    bt = result["backtest"]
    diag = result["diagnostics"]
    unc = result["uncertainty"]

    print(f"\n{RULE}\nSPECIFICATION (chosen from diagnostics, not assumed)\n{RULE}")
    for name, res in diag["stationarity"]["transforms"].items():
        print(f"  {name:26s} ADF p={res['adf']['pvalue']:.4f}  "
              f"KPSS p={res['kpss']['pvalue']:.4f}  {res['verdict']}")
    sel = diag["order_selection"]
    best = sel["best_by_aic"]
    print(f"\n  implied d={diag['stationarity']['implied_d']}, "
          f"D={diag['stationarity']['implied_D']}")
    print(f"  best of {sel['n_candidates']} candidates by AIC: "
          f"SARIMA{tuple(best['order'])}{tuple(best['seasonal_order'])} "
          f"(aic={best['aic']:.1f}, bic={best['bic']:.1f})")

    r = diag["residuals"]
    print("\n  residual checks on the fitted model:")
    for lag, res in r["ljung_box"].items():
        verdict = "no leftover autocorrelation" if res["passes_5pct"] else "some structure remains"
        print(f"    Ljung-Box({lag}): p={res['pvalue']:.4f}  {verdict}")
    print(f"    Jarque-Bera:    p={r['jarque_bera']['pvalue']:.2e}  "
          f"skew={r['skew']:.2f}  kurtosis={r['kurtosis']:.1f}")

    print(f"\n{RULE}\nBACKTEST ({bt['n_origins']} origins, "
          f"{bt['first_origin']} -> {bt['last_origin']}, horizon {bt['horizon']})\n{RULE}")
    print(f"  {'model':<20}{'index MAE':>11}{'RMSE':>9}{'YoY MAE pp':>13}{'vs baseline':>13}")
    ranked = sorted(bt["models"].items(), key=lambda kv: kv[1]["index_mae"])
    for name, s in ranked:
        print(f"  {name:<20}{s['index_mae']:>11.3f}{s['index_rmse']:>9.3f}"
              f"{s['yoy_rate_mae_pp']:>13.2f}{s['index_mae_improvement_pct']:>12.1f}%")

    print(f"\n{RULE}\nUNCERTAINTY\n{RULE}")
    for name, cov in unc["coverage"].items():
        print(f"  {name:<20} nominal 95% interval covered "
              f"{cov['empirical_coverage'] * 100:5.1f}% of outturns "
              f"(n={cov['n']}, mean width {cov['mean_width']:.2f})")
        print(f"  {'':<20} {cov['verdict']}")
    conf = unc["conformal"]
    if "empirical_coverage" in conf:
        print(f"  {'sarima conformal':<20} nominal 95% interval covered "
              f"{conf['empirical_coverage'] * 100:5.1f}% of outturns "
              f"(n={conf['n']}, mean width {conf['mean_width']:.2f})")
        print(f"  {'':<20} {conf['verdict']}")

    q = unc["pinball_quantile_gb"]
    g = unc["pinball_sarima_gaussian"]
    if "mean_pinball" in q and "mean_pinball" in g:
        better = "quantile gradient boosting" if q["mean_pinball"] < g["mean_pinball"] else "SARIMA"
        print(f"\n  mean pinball loss: quantile GB {q['mean_pinball']:.4f} "
              f"vs SARIMA {g['mean_pinball']:.4f}  ({better} is sharper)")

    if result.get("tuning"):
        t = result["tuning"]
        print(f"\n{RULE}\nGRADIENT BOOSTING TUNING "
              f"({t['n_splits']}-fold forward chaining)\n{RULE}")
        print(f"  best params: {t['best_params']}")
        print(f"  best CV MAE {t['best_cv_mae']:.6f} vs config default "
              f"{t['config_default_cv_mae']:.6f} "
              f"({t['improvement_vs_default_pct']:+.1f}%)")

    fwd = result["forward"]
    cols = ["sarima", "sarima_lower_95", "sarima_upper_95", "implied_yoy_sarima_pct"]
    print(f"\n{RULE}\nFORWARD 12-MONTH FORECAST\n{RULE}")
    print(fwd[cols].round(2).to_string())

    print(f"\nFigures -> {result['figures']['series_overview'].parent}")
    print(f"Metrics -> {result['metrics_dir']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="UK CPI forecasting pipeline")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--skip-tuning", action="store_true",
                        help="skip the gradient-boosting hyperparameter search")
    parser.add_argument("--quiet", action="store_true", help="log warnings only")
    args = parser.parse_args()

    _configure_logging(args.quiet)
    _print_summary(run(args.config, skip_tuning=args.skip_tuning))


if __name__ == "__main__":
    main()
