# Forecasting UK consumer price inflation twelve months ahead

A technical report on the method, the results and the limitations.

---

## Summary for the general reader

The Consumer Prices Index (CPI) is the official measure of what a typical basket of
goods and services costs in the UK. This project asks a narrow question and tries to
answer it carefully:

> Given the CPI up to today, what will it be over the next twelve months, and how much
> should anyone trust that answer?

Four things came out of the work.

**A simple model is hard to beat.** Five forecasting methods were compared on the same
honest test. The best of them was exponential smoothing, a classical technique older
than most machine learning, which was wrong by an average of 0.94 percentage points
when predicting the inflation rate a year ahead. A gradient-boosting machine learning
model came last of the four real contenders. That result is reported as it came out.

**Adding economic drivers helped, but only a little.** Unemployment, wage growth and
factory input prices were added to the model in a way that guarantees the forecast
never peeks at data from the future. They improved accuracy by about 7% over the same
model without them. That is real but modest, and it is smaller than the gap between
the simplest and the best method.

**The published uncertainty was too confident.** This is the most important finding.
The standard model reports a "95% confidence interval", which should contain the true
answer 95 times out of 100. In testing it contained the truth only 83 times out of 100,
and the gap widened the further ahead it looked. A user trusting that interval would
have been surprised roughly three times more often than the model implied.

**That problem is fixable.** Replacing the textbook interval with one calibrated
against the model's own past mistakes lifted coverage from 83% to 91%, at the cost of
intervals about 65% wider. The honest interval is the wider one.

The current forecast, made in June 2026, points to inflation of roughly 2.6% to 3.2%
over the coming year, but the calibration work above is the reason to treat the
narrower version of that range with suspicion.

---

## 1. The question and the data

The target is ONS series `D7BT`, the CPI all items index (2015 = 100), monthly from
January 1988 to May 2026, 461 observations. The forecast horizon is twelve months.
Results are reported both on the index level and on the year-on-year inflation rate
implied by the forecast, because the second is the number a policy reader actually
cares about.

Three exogenous drivers were added, each chosen for an economic reason rather than by
trawling for correlations:

| Series | What it measures | Why it might lead inflation |
|---|---|---|
| `MGSX` | Unemployment rate | Labour market slack, the Phillips curve channel |
| `KAI9` | Average weekly earnings, regular pay growth | Wage pass through into unit labour costs |
| `GHIP` | Producer input price index | Cost push, upstream of shop prices |

Full provenance, licensing and refresh instructions are in
[`DATA_SOURCE.md`](DATA_SOURCE.md). All data are used under the Open Government
Licence v3.0.

![CPI index 1988 to 2026](outputs/figures/series_overview.png)

---

## 2. Choosing the model from evidence

The starting point of this project asserted a SARIMA specification. The current version
derives it, which is the part most worth scrutinising.

### 2.1 How much differencing?

Two tests were run on the log index and on each candidate transformation. They have
opposite null hypotheses, so agreement between them is much stronger evidence than
either alone: the Augmented Dickey-Fuller test nulls a unit root, while KPSS nulls
stationarity.

| Transformation | ADF p | KPSS p | Verdict |
|---|---|---|---|
| Level | 0.348 | 0.010 | Non stationary, both agree |
| First difference | 0.006 | 0.030 | Ambiguous, the tests disagree |
| Seasonal difference | 0.022 | 0.100 | Stationary, both agree |
| Both differences | <0.001 | 0.100 | Stationary, both agree |

Applying one regular and one seasonal difference is the only transformation both tests
call stationary with a decisive ADF result, giving **d = 1 and D = 1**.

### 2.2 Which autoregressive and moving average orders?

![ACF and PACF](outputs/figures/diagnostics_acf_pacf.png)

The autocorrelation function of the doubly differenced series has a sharp negative
spike at lag 12 (-0.31), the classic signature of a seasonal moving average term. The
partial autocorrelation function also spikes at lag 12 (-0.40) and again at lag 24,
which argues for a seasonal autoregressive term alongside it.

A grid search over 35 specifications, holding d and D fixed at the values the unit
root tests implied, confirmed the visual reading:

| Specification | AIC | BIC | Backtest index MAE |
|---|---|---|---|
| **SARIMA(1,1,1)(1,1,1)₁₂** | **-3824.2** | **-3803.8** | **1.227** |
| SARIMA(2,1,1)(1,1,1)₁₂ | -3820.6 | -3796.1 | 1.269 |
| SARIMA(2,1,1)(0,1,1)₁₂ | -3816.2 | -3795.8 | 1.256 |
| SARIMA(1,1,1)(0,1,1)₁₂ | -3815.1 | -3798.8 | 1.245 |

The winner is unanimous across AIC, BIC and out-of-sample backtest error. Note that the
last row is the specification this project previously asserted without justification;
the evidence prefers adding the seasonal autoregressive term, so the config was changed.

Reporting the backtest column matters. In-sample information criteria and out-of-sample
accuracy do not have to agree, and if they had disagreed the out-of-sample result would
have won. `tests/test_diagnostics.py` asserts that the config still matches what the
search selects, so a future data refresh cannot silently invalidate this section.

### 2.3 Are the residuals well behaved?

![Residual diagnostics](outputs/figures/diagnostics_residuals.png)

Two findings here, one of them unfavourable, and both matter downstream.

**Some structure remains.** Ljung-Box p-values are 0.025 at lag 12 and 0.023 at lag 24.
Both sit below the 5% threshold, so the model has not extracted quite everything. The
effect is small, and widening the search did not fix it, but it is a genuine limitation
rather than a rounding detail.

**The residuals are not normal.** Jarque-Bera rejects normality overwhelmingly
(p ≈ 10⁻¹⁶⁶) with kurtosis of 9.4 against 3 for a normal distribution. The distribution
is sharply peaked with fat tails. Crucially, the largest residuals are identifiable
economic events rather than noise or modelling error:

* **April 1991**: the VAT rise from 15% to 17.5%
* **April 2022 and October 2022**: the two Ofgem energy price cap increases

This is the finding that motivates the whole of section 4. The textbook prediction
interval assumes normal errors, and the data reject that assumption decisively.

One methodological note worth recording. Extracting these residuals correctly requires
discarding the state space filter's burn-in period. Including it puts values around 3.9
on a log scale next to a settled standard deviation of 0.003, which pushes the measured
kurtosis into the hundreds and makes every normality test meaningless. The code takes
the burn-in length from statsmodels rather than guessing, and a test pins the behaviour
down.

![STL decomposition](outputs/figures/diagnostics_decomposition.png)

---

## 3. Results

Models are compared on an expanding-window, rolling-origin backtest across **54
forecast origins from December 2012 to March 2026**. At each origin a model sees only
the data available at that point, forecasts twelve months ahead, and is scored against
the eventual outturn. This produces a distribution of out-of-sample errors rather than
one lucky split.

| Model | Index MAE | RMSE | YoY rate MAE (pp) | vs baseline |
|---|---|---|---|---|
| **ETS (Holt-Winters)** | **1.101** | **1.858** | **0.94** | **+47.9%** |
| SARIMAX (lagged drivers) | 1.146 | 1.879 | 0.99 | +45.8% |
| SARIMA | 1.227 | 1.993 | 1.06 | +42.0% |
| Gradient boosting | 1.261 | 1.945 | 1.10 | +40.4% |
| Seasonal naive with drift (baseline) | 2.114 | 3.087 | 1.87 | baseline |

![Model comparison](outputs/figures/model_comparison.png)

Read the year-on-year column as: *twelve months out, the ETS forecast of the inflation
rate is within about 0.94 percentage points of the outturn on average*, against 1.87
points for naively repeating last year's pattern.

**Exponential smoothing wins, which was not the expected result.** ETS beats the
carefully specified SARIMA by 10% on index MAE. Both are classical methods, but they
get there differently: SARIMA models the correlation structure of the differenced
series, whereas ETS maintains explicit level, trend and seasonal components and damps
the trend. On a series this smooth and this strongly seasonal, the damped trend appears
to be the more robust choice over a twelve month horizon. This was not the hypothesis
going in, and the extra benchmark earned its place by overturning it.

**Gradient boosting comes last of the four.** With proper time-series cross-validation
and a hyperparameter search behind it, the learner still trails every classical method.
That is the honest and fairly predictable outcome on a single, clean, strongly seasonal
macro series with a few hundred observations. Flexible learners need either more data or
more predictors to pay for their variance, and here they have neither. Saying so is part
of the analysis rather than an embarrassment to be tuned away.

![Backtest window](outputs/figures/backtest_window.png)

### 3.1 Do the exogenous drivers help?

Yes, modestly. SARIMAX improves on the equivalent univariate SARIMA by **6.6%** on
index MAE (1.146 against 1.227), using identical orders so the comparison isolates the
contribution of the drivers.

That improvement is real, but three caveats keep it in proportion. It is smaller than
the gap between SARIMA and plain ETS, so a better univariate model beat a worse model
with extra data. The drivers must be lagged a full twelve months to stay honest, which
is a long remove from the thing being predicted. And the wage series begins only in
March 2001, so the exogenous model trains on materially less history than its
univariate rivals.

![Exogenous drivers](outputs/figures/exog_drivers.png)

### 3.2 Why the leakage question decides whether to believe that

An exogenous forecast that reads the future is the easiest way to produce an impressive
and worthless result. If the model predicting CPI for month T+12 is fed the
unemployment rate actually recorded in T+12, it will look excellent and be useless.

The approach taken here is **lagged exogenous regressors, with the lag set equal to the
forecast horizon**. Every regressor attached to target month t holds the driver value
from month t minus 12. Forecasting T+1 through T+12 from origin T therefore needs
driver values for T-11 through T, all of which existed at T. No future value is read at
any horizon, by construction.

The alternative was to forecast the drivers themselves and feed those forecasts in.
That was rejected because it buries the error of three additional forecasting models
inside the headline result and makes the honest attribution of accuracy much harder.
The chosen route trades statistical power for a claim that can actually be verified.

A second layer of protection truncates the driver history at the forecast origin before
any processing, so even an interpolation across a gap cannot pull a later value
backwards over the cutoff.

The claim is verified rather than asserted. `tests/test_exog_leakage.py` corrupts every
driver value after the origin with obvious nonsense, refits, and requires the forecast
to be bit for bit identical. To confirm the test can actually fail, the same experiment
was run against a deliberately leaky variant using a one month lag with the truncation
removed:

| Variant | Change in forecast when the future is corrupted |
|---|---|
| Shipped design (12 month lag, truncated at origin) | **0.000** |
| Leaky variant (1 month lag, no truncation) | 110.3 index points |

There is also a real world argument for the long lag on these particular series. UK
labour market data are published with a lag of roughly two months, so the unemployment
rate for April 2026 was not available until well into June 2026. A contemporaneous
specification could not have been run in real time anyway.

### 3.3 The machine learning model, done properly

The gradient-boosting model was given a fair chance rather than a token one. A grid of
24 hyperparameter combinations was searched under five-fold forward-chaining
cross-validation, where every validation fold sits entirely after the data used to fit
it. Ordinary k-fold would let the model train on the future and score itself on the
past.

The search preferred a shallower, smaller model than the default (200 trees at depth 2
rather than 400 at depth 3), improving cross-validated error by 5.6%. The direction is
informative: on this problem the learner does better when it is constrained, which is
what one expects when data are scarce relative to model flexibility.

![Feature importance](outputs/figures/feature_importance.png)

Permutation importance is measured out of sample and reported alongside the cheaper
impurity-based measure, because the two frequently disagree and permutation importance
is closer to what a reader means by the word.

The importance ranking also explains why this model loses. The top features are month
dummies, not lagged changes: December and March dominate, with the first lagged
difference far behind. Since the target is next month's change, those two dummies are
picking up the January sales discounting and the April reset of regulated prices,
duties and VAT-sensitive items, which are the two largest seasonal movements in UK
consumer prices.

In other words the learner is spending most of its capacity rediscovering the seasonal
pattern that SARIMA and ETS encode structurally for free, and it has little left over
for anything else. That is a satisfying diagnosis rather than a mystery: on a strongly
seasonal series, a model that must learn seasonality from dummies starts a long way
behind one built around it.

---

## 4. Uncertainty, the part that matters most

A forecast without a trustworthy interval is half a forecast. A model reporting a 95%
interval is making a testable claim, and this section tests it.

### 4.1 The stated intervals are too confident

![Calibration](outputs/figures/calibration.png)

| Interval | Nominal | Empirical coverage | Mean width | Verdict |
|---|---|---|---|---|
| SARIMA, Gaussian | 95% | **83.2%** | 3.85 | Overconfident |
| SARIMAX, Gaussian | 95% | 81.3% | 3.82 | Overconfident |
| SARIMA, conformal | 95% | **91.3%** | 6.37 | Closer, still short |

Across 626 out-of-sample forecasts the nominal 95% interval contained the outturn 83.2%
of the time. Errors that should have landed outside the interval one time in twenty
did so closer to one time in six.

The failure worsens with horizon, which is exactly the wrong direction for a
twelve-month forecast:

| Horizon | 1 | 3 | 6 | 9 | 12 |
|---|---|---|---|---|---|
| Gaussian coverage | 85.2% | 90.6% | 82.7% | 82.4% | **78.0%** |
| Conformal coverage | 91.3% | 93.3% | 88.6% | 90.7% | **90.5%** |

This is not a surprise given section 2.3. The interval assumes normally distributed
errors; the residuals have kurtosis of 9.4 and their biggest excursions are VAT changes
and energy price caps. Fat tails mean extreme outcomes arrive more often than the
normal distribution allows, so an interval sized on that assumption is too narrow.

### 4.2 Calibrating against the model's own mistakes

Split conformal prediction replaces the distributional assumption with the empirical
distribution of past out-of-sample errors at the same horizon. For each horizon h, the
absolute errors the model made at horizon h at earlier origins supply the interval
half-width, with the standard finite-sample correction.

It requires only that recent errors resemble future ones, rather than that they follow
any particular distribution. That is a much weaker assumption than normality and, on
this evidence, a much better founded one.

Coverage improves from 83.2% to 91.3%, and the by-horizon profile flattens out instead
of degrading. The price is honesty about width: the conformal interval is about 65%
wider. That is the point. The narrow interval was not more informative, it was wrong.

The evaluation is genuinely out of sample. The half-width applied at each origin is
calibrated only on origins strictly before it. Calibrating and scoring on the same
origins would report near perfect coverage by construction, which is a trap worth
naming because it is easy to fall into.

Conformal still falls short of the nominal 95%. The exchangeability assumption is the
weak point: forecast errors from a macro series are not exchangeable across a
structural break, and this backtest window contains a large one.

### 4.3 Quantile forecasts and the pinball loss

Coverage alone can be gamed by reporting absurdly wide intervals, so the quantile
forecasts are scored with the pinball loss, the proper scoring rule for quantiles. It
is minimised in expectation exactly at the true quantile.

A quantile gradient-boosting model was fitted, one sub-model per quantile, trained
directly on the pinball loss. To compare like with like, the SARIMA's Gaussian
interval was converted into the same quantiles by backing out its implied standard
deviation.

| Quantile | 0.05 | 0.25 | 0.50 | 0.75 | 0.95 | Mean |
|---|---|---|---|---|---|---|
| Quantile gradient boosting | 0.141 | 0.376 | 0.561 | 0.519 | 0.201 | **0.360** |
| SARIMA, Gaussian | 0.176 | 0.473 | 0.614 | 0.573 | 0.342 | 0.435 |

The quantile learner is better at every single quantile, improving mean pinball loss by
17%. Its central 90% interval also covers 91.7% of outturns against a nominal 90%,
which is close to honest calibration.

This is worth pausing on, because it complicates the story in section 3. **The
gradient-boosting model is the worst of the four at point forecasting and the best at
quantifying its own uncertainty.** Those are different tasks, and a model can be good
at one and poor at the other. Ranking models on point accuracy alone would have hidden
this entirely.

---

## 5. Honest limitations

**The residuals still contain structure.** Ljung-Box fails at the 5% level at both lags
tested. The specification is good but not complete.

**Conformal coverage is still below nominal.** 91.3% against a promised 95%. Better than
83%, but a user should read it as roughly a 90% interval.

**The backtest window contains one enormous shock.** The 2021 to 2023 inflation surge
dominates the error distribution, and 54 origins is not many independent observations
when each forecast overlaps its neighbours. The confidence intervals around the model
rankings are wider than the point estimates suggest, and the gap between ETS and
SARIMAX is not large enough to call decisively.

**The models are univariate in spirit.** Even SARIMAX uses three drivers at a twelve
month lag. There is no monetary policy channel, no exchange rate, no energy price, and
no expectations term. A serious inflation forecasting system would have all of these.

**Structural breaks are not modelled.** VAT changes and energy price cap resets are
visible in the residuals as outliers. They were left in rather than dummied out,
because removing them in-sample would flatter the diagnostics without improving genuine
out-of-sample forecasts.

**Nothing here is a nowcast.** The CPI data end in May 2026 and the exogenous series
have their own publication lags. A production system would need vintage data, meaning
the values as they were first published rather than as they were later revised. This
project uses the current vintage throughout, which is a mild optimism common to almost
all published backtests but worth naming.

---

## 6. What I would do next

In rough order of expected value:

1. **Model the shocks explicitly.** Intervention dummies for VAT changes and energy
   price cap resets would address both the residual autocorrelation and the fat tails,
   and these dates are known in advance, so it would not compromise the backtest.
2. **Forecast the components rather than the aggregate.** CPI is an aggregate of
   twelve divisions with very different dynamics. Energy and food are volatile and
   partly predictable from futures prices; services inflation is persistent. Forecasting
   divisions and aggregating is the approach central banks actually use.
3. **Combine the forecasts.** ETS and SARIMAX make different errors, and a simple
   average of competing forecasts very often beats the best individual model. This is
   cheap to try and would likely be the fastest real improvement.
4. **Use vintage data.** Rebuild the backtest on data as first published to remove the
   revision optimism described above.
5. **Extend the conformal method.** Weighted or adaptive conformal prediction relaxes
   the exchangeability assumption and should close the remaining coverage gap around
   structural breaks.

---

## 7. Reproducing this

```bash
pip install -r requirements.txt
python run.py
```

Every figure and number in this report is regenerated from the committed raw CSVs by
that one command. There are no manual steps and no network access is required.

```bash
make test    # 42 tests
make lint    # ruff
make run     # the full analysis
```

Continuous integration runs the linter and the test suite on Python 3.11 and 3.12, and
separately reproduces the whole analysis from a clean checkout, which is the check that
actually proves reproducibility.

*Contains public sector information licensed under the Open Government Licence v3.0.*
