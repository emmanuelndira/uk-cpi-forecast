# UK CPI forecasting, a reproducible analytical pipeline

Forecasting the UK Consumer Prices Index twelve months ahead from official ONS data,
built as a reproducible analytical pipeline (RAP): configuration driven, modular,
tested, and reproducible from a single command.

The question it answers: **given the CPI index up to today, what is the index, and the
year-on-year inflation rate, likely to be over the next twelve months, and how much can
we trust that forecast?**

```bash
pip install -r requirements.txt
python run.py
```

That reproduces every figure and metric below from the committed raw data, with no
network access and no manual steps.

**[Read the full report](REPORT.md)** for the method, the evidence and the limitations.

---

## Results

Five models evaluated on an **expanding-window, rolling-origin backtest** across **54
forecast origins from December 2012 to March 2026**. At each origin the model sees only
the data available at that point, forecasts twelve months ahead, and is scored against
the eventual outturn.

| Model | Index MAE | YoY rate MAE (pp) | vs baseline |
|---|---|---|---|
| **ETS (Holt-Winters)** | **1.101** | **0.94** | **+47.9%** |
| SARIMAX (lagged ONS drivers) | 1.146 | 0.99 | +45.8% |
| SARIMA(1,1,1)(1,1,1)₁₂ | 1.227 | 1.06 | +42.0% |
| Gradient boosting | 1.261 | 1.10 | +40.4% |
| Seasonal naive with drift (baseline) | 2.114 | 1.87 | baseline |

![Model comparison](outputs/figures/model_comparison.png)

Three findings worth stating plainly:

**Exponential smoothing wins, and that was not the expectation.** ETS beats the
carefully specified SARIMA by 10%. The gradient-boosting learner comes last of the four
real contenders even after a proper hyperparameter search. On a single, clean, strongly
seasonal macro series with a few hundred observations, classical methods are hard to
beat, and reporting that is part of the analysis.

**The exogenous drivers help, modestly.** SARIMAX improves on the equivalent univariate
SARIMA by 6.6%. Real, but smaller than the gap between SARIMA and plain ETS.

**The published uncertainty was too confident.** The nominal 95% prediction interval
contained the outturn only 83.2% of the time, degrading to 78% at a twelve month
horizon. Conformal calibration lifts that to 91.3%. This is the most important result
in the project.

![Calibration](outputs/figures/calibration.png)

---

## What makes this more than a forecast

### The specification is derived, not asserted

ADF and KPSS agree the log index needs one regular and one seasonal difference. A grid
search over 35 candidate orders then ranks **SARIMA(1,1,1)(1,1,1)₁₂** first on AIC, on
BIC, and on out-of-sample backtest error. A test asserts the config still matches what
the search selects, so a future data refresh cannot silently invalidate the
justification.

![ACF and PACF](outputs/figures/diagnostics_acf_pacf.png)

Residual diagnostics are reported including the unflattering ones. Ljung-Box fails
marginally at the 5% level, and Jarque-Bera rejects normality decisively with kurtosis
of 9.4. The largest residuals are identifiable events: the 1991 VAT rise and the two
2022 Ofgem energy price cap increases.

![Residual diagnostics](outputs/figures/diagnostics_residuals.png)

### Uncertainty is measured, not assumed

The residual normality test above is precisely why the Gaussian intervals fail. Three
things follow from it:

* **Empirical coverage** of every interval, overall and by horizon.
* **Split conformal intervals** calibrated on past out-of-sample errors, needing no
  distributional assumption. Evaluated strictly out of sample, calibrating only on
  origins before the one being scored.
* **Pinball loss** on quantile forecasts, the proper scoring rule. The quantile
  gradient-boosting model beats the SARIMA's Gaussian quantiles by 17%, so the worst
  point forecaster here is the best at quantifying its own uncertainty.

### The exogenous model provably cannot see the future

Drivers are lagged by a full forecast horizon, so a forecast made at origin `T` reads
only driver values from `T` or earlier. The driver history is also truncated at the
origin before any processing.

The claim is verified rather than asserted. The test suite corrupts every driver value
after the origin and requires the forecast to be unchanged. That test was itself checked
against a deliberately leaky variant to confirm it can fail:

| Variant | Forecast change when the future is corrupted |
|---|---|
| Shipped design | **0.000** |
| Leaky variant (1 month lag, no truncation) | 110.3 index points |

---

## Approach

**Data.** ONS series `D7BT` (CPI all items, 2015 = 100), monthly, January 1988 to May
2026. Three exogenous drivers: `MGSX` (unemployment rate), `KAI9` (average weekly
earnings regular pay growth) and `GHIP` (producer input prices). All under the Open
Government Licence v3.0. See [`DATA_SOURCE.md`](DATA_SOURCE.md). Series are validated on
load for continuous monthly frequency, no gaps and positive values.

**Models.**

* *Seasonal naive with drift*, the baseline any real model must beat.
* *SARIMA*, orders chosen by the diagnostics above, with principled prediction
  intervals.
* *ETS (Holt-Winters)*, additive damped trend with additive seasonality, a second
  classical opinion reached by a different route.
* *SARIMAX*, the same orders plus lagged ONS drivers.
* *Gradient boosting*, trees over engineered lag features, predicting the
  month-on-month change and applied recursively, plus a quantile variant.

**Evaluation.** Rolling-origin backtest emitting one tidy row per model, origin and
horizon. Coverage, pinball loss and conformal calibration are all computed from that
single table, so no result comes from a different evaluation than the headline numbers.

**Reproducibility.** Every choice lives in [`config/config.yaml`](config/config.yaml).
No magic numbers are buried in code.

---

## Repository layout

```
uk-cpi-forecast/
├── config/config.yaml          # single source of truth for all parameters
├── data/raw/                   # ONS series + the scripts that build the CSVs
├── src/
│   ├── data.py                 # load, validate, year-on-year helper
│   ├── diagnostics.py          # ADF, KPSS, ACF/PACF, STL, residuals, order search
│   ├── exog.py                 # lagged exogenous drivers, leakage-free by design
│   ├── features.py             # supervised feature engineering
│   ├── models.py               # baseline / SARIMA / ETS / SARIMAX / gradient boosting
│   ├── backtest.py             # rolling-origin engine, tidy records
│   ├── uncertainty.py          # coverage, conformal intervals, pinball loss
│   ├── tuning.py               # time-series CV, hyperparameter search, importance
│   ├── evaluate.py             # index and inflation-rate metrics
│   ├── plots.py                # figures
│   └── pipeline.py             # orchestration
├── tests/                      # 42 tests, including the leakage proof
├── outputs/                    # figures + metrics (regenerated)
├── REPORT.md                   # the full written analysis
└── run.py                      # entry point
```

## Development

```bash
make setup   # install runtime and dev dependencies
make test    # 42 tests
make lint    # ruff
make run     # the full analysis
make data    # refresh the committed CSVs from the ONS website
```

Continuous integration runs the linter and the tests on Python 3.11 and 3.12, and
separately reproduces the entire analysis from a clean checkout.

---

## Honest limitations

* Residuals still show mild autocorrelation, so the specification is good but not
  complete.
* Conformal coverage reaches 91.3% against a nominal 95%, so the intervals should be
  read as roughly 90%.
* 54 overlapping origins is not many independent observations, and the 2021 to 2023
  surge dominates the error distribution. The gap between ETS and SARIMAX is not large
  enough to call decisively.
* No monetary policy, exchange rate or expectations channel. Even SARIMAX uses only
  three drivers at a twelve month lag.
* The analysis uses the current data vintage rather than data as first published, a
  mild optimism common to most published backtests.

Full discussion, and what I would do next, in [REPORT.md](REPORT.md).

*Data: Office for National Statistics. Contains public sector information licensed under
the Open Government Licence v3.0.*
