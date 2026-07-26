"""End-to-end orchestration: load -> validate -> backtest -> fit -> forecast -> report."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import PROJECT_ROOT, load_config
from .backtest import run_backtest
from .data import load_raw, write_processed, yoy_rate
from .models import build_models
from . import plots


def _metrics_dir(cfg: dict) -> Path:
    d = PROJECT_ROOT / cfg["output"]["metrics_dir"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def run(config_path: str = "config/config.yaml") -> dict:
    cfg = load_config(config_path)
    horizon = cfg["forecast"]["horizon"]

    # 1. Data
    series = load_raw(cfg)
    write_processed(series, cfg)
    print(f"Loaded {len(series)} months: {series.index[0].date()} -> {series.index[-1].date()}")

    # 2. Backtest
    print("Running rolling-origin backtest ...")
    bt = run_backtest(series, cfg)
    print(f"  {bt['n_origins']} origins ({bt['first_origin']} -> {bt['last_origin']})")
    for name, s in bt["models"].items():
        print(f"  {name:18s} index MAE={s['index_mae']:.3f}  "
              f"YoY-rate MAE={s['yoy_rate_mae_pp']:.2f}pp  "
              f"vs baseline={s['index_mae_improvement_pct']:+.1f}%")

    # 3. Illustrative backtest window (fit on data up to a fixed recent origin)
    demo_origin = pd.Timestamp("2023-06-01")
    demo_fc = {}
    for name, model in build_models(cfg).items():
        model.fit(series.loc[:demo_origin])
        demo_fc[name] = model.forecast(horizon)

    # 4. Final fit on ALL data + forward forecast with SARIMA intervals
    models = build_models(cfg)
    forward = {}
    for name, model in models.items():
        model.fit(series)
        forward[name] = model.forecast(horizon)
    sarima_mean, sarima_lo, sarima_hi = models["sarima"].forecast_interval(horizon)

    # 5. Figures
    figs = {
        "series_overview": plots.plot_series_overview(series, cfg),
        "backtest_window": plots.plot_backtest_window(series, demo_fc, demo_origin, cfg),
        "model_comparison": plots.plot_model_comparison(bt["models"], cfg),
        "forward_forecast": plots.plot_forward_forecast(series, sarima_mean, sarima_lo, sarima_hi, cfg),
    }

    # 6. Persist metrics and forward forecast
    mdir = _metrics_dir(cfg)
    with open(mdir / "backtest_metrics.json", "w") as f:
        json.dump(bt, f, indent=2)

    forward_df = pd.DataFrame({name: fc for name, fc in forward.items()})
    forward_df["sarima_lower_95"] = sarima_lo
    forward_df["sarima_upper_95"] = sarima_hi
    forward_df["implied_yoy_sarima_pct"] = (forward_df["sarima"] /
        series.reindex(forward_df.index - pd.offsets.MonthBegin(12)).values - 1) * 100
    forward_df.index.name = "date"
    forward_df.to_csv(mdir / "forward_forecast.csv")

    print("\nForward 12-month SARIMA forecast (index):")
    print(forward_df[["sarima", "sarima_lower_95", "sarima_upper_95"]].round(1).to_string())
    print(f"\nFigures -> {figs['series_overview'].parent}")
    print(f"Metrics -> {mdir}")

    return {"backtest": bt, "figures": figs, "forward_csv": str(mdir / 'forward_forecast.csv')}


if __name__ == "__main__":
    run()
