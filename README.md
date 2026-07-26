# UK CPI Forecasting — a reproducible analytical pipeline

Forecasting the UK Consumer Prices Index (CPI) 12 months ahead from official ONS
data, built as a reproducible analytical pipeline (RAP): configuration-driven,
modular, tested, and reproducible from a single command.

The question it answers: **given the CPI index up to today, what is the index — and
the year-on-year inflation rate — likely to be over the next 12 months, and how much
can we trust that forecast?**

```bash
pip install -r requirements.txt
python run.py
```

That reproduces every figure and metric below from the committed raw data.

---

## Results

Models are evaluated with an **expanding-window, rolling-origin backtest** across
**54 forecast origins (Dec 2012 → Mar 2026)**. At each origin the model sees only the
data available at that point, forecasts 12 months ahead, and is scored against the
eventual outturn. This avoids look-ahead leakage and reports a distribution of
out-of-sample errors rather than one lucky split.

| Model | Index MAE | YoY-rate MAE (pp) | vs. baseline |
|---|---|---|---|
| Seasonal-naive + drift (baseline) | 2.11 | 1.87 | — |
| **SARIMA (1,1,1)(0,1,1)₁₂** | **1.25** | **1.08** | **+40.7%** |
| Gradient boosting (lag features) | 1.26 | 1.10 | +40.4% |

Read the YoY column as: *twelve months out, the SARIMA forecast of the inflation rate
is within roughly 1.1 percentage points of the outturn on average* — a meaningful
improvement on the ~1.9pp you get from naively repeating last year's pattern.

Both models beat the baseline by ~40%. SARIMA edges the gradient-boosting learner
here, which is the honest and expected outcome: on a single, clean, strongly seasonal
macro series, a well-specified classical model is hard to beat, and saying so is part
of the analysis.

![CPI index, 1988–2026](outputs/figures/series_overview.png)

![Model comparison](outputs/figures/model_comparison.png)

![12-month backtest window from June 2023](outputs/figures/backtest_window.png)

![Forward 12-month forecast](outputs/figures/forward_forecast.png)

---

## Approach

**Data.** ONS series `D7BT` (CPI All Items index, 2015 = 100), monthly, Jan 1988 –
May 2026 (461 observations), under the Open Government Licence. See
[`DATA_SOURCE.md`](DATA_SOURCE.md). The series is validated on load — continuous
monthly frequency, no gaps, positive values — before anything downstream runs.

**Models.**
- *Seasonal-naive with drift* — the baseline that must be beaten before any model earns its place.
- *SARIMA* — seasonal ARIMA on the log index; differencing handles the trend and the annual seasonal cycle, and it provides principled prediction intervals.
- *Gradient boosting* — trees over engineered lag/rolling/seasonal features, predicting the month-on-month change and applied recursively for multi-step forecasts.

**Evaluation.** Rolling-origin backtest with metrics on both the index level (MAE,
RMSE, MAPE) and the derived year-on-year inflation rate (MAE in percentage points),
plus error broken down by forecast horizon.

**Reproducibility.** All choices — model orders, feature lags, backtest window,
horizon — live in [`config/config.yaml`](config/config.yaml). No magic numbers are
buried in code. A fresh clone produces identical outputs.

---

## Repository layout

```
uk-cpi-forecast/
├── config/config.yaml         # single source of truth for all parameters
├── data/
│   ├── raw/                    # ONS series + the script that builds the CSV
│   └── processed/              # validated series (regenerated)
├── src/
│   ├── data.py                # load + validate + YoY helper
│   ├── features.py            # supervised feature engineering (no leakage)
│   ├── models.py              # baseline / SARIMA / gradient boosting
│   ├── backtest.py            # rolling-origin evaluation engine
│   ├── evaluate.py            # index + inflation-rate metrics
│   ├── plots.py               # figures
│   └── pipeline.py            # orchestration
├── tests/                     # pytest: validation, leakage, metrics, model contract
├── outputs/                   # figures + metrics (regenerated)
├── run.py                     # entry point
└── requirements.txt
```

## Tests

```bash
python -m pytest
```

Covers data validation, absence of future leakage in the feature matrix, metric
correctness against hand-computed values, and the model forecast contract.

---

## Notes and honest limitations

- The index is highly seasonal and, over 40 years, close to a smooth exponential
  trend; that is exactly the regime where SARIMA is strong, so its win over the ML
  model is unsurprising rather than a failure of the learner.
- A single univariate series has a ceiling. The natural next step is exogenous
  drivers (energy prices, wage growth, GBP) via `SARIMAX` — the code path already
  supports adding regressors.
- Prediction intervals are the model's own; they widen sensibly with horizon but
  assume the estimated error structure holds, which breaks around genuine shocks
  (visible in the 2022 surge).

*Data: Office for National Statistics, series D7BT. Contains public sector
information licensed under the Open Government Licence v3.0.*
