# Data provenance

All data come from the Office for National Statistics (ONS) and are used under the
Open Government Licence v3.0. Every series below is committed to the repository as a
CSV, so the pipeline runs with no network access and a fresh clone reproduces the
published figures exactly.

## Target series

**CPI INDEX 00: ALL ITEMS (2015 = 100)**

| Field | Value |
|---|---|
| Series ID | `D7BT` |
| Dataset | `MM23` |
| Coverage | Monthly, January 1988 to May 2026 (461 observations) |
| Source page | https://www.ons.gov.uk/economy/inflationandpriceindices/timeseries/d7bt/mm23 |
| Licence | Open Government Licence v3.0 |
| Committed file | `data/raw/cpi_d7bt_mm23.csv` |
| Build script | `data/raw/build_raw_csv.py` |

The build script holds the transcribed ONS "full unfiltered time series". To refresh
with a newer release, download the CSV from the source page, replace the values, and
re-run the pipeline.

## Exogenous drivers

Three monthly series that plausibly lead consumer price inflation. Each was chosen for
an economic reason rather than by searching for correlations, which matters because a
driver picked for its backtest performance is really just another fitted parameter.

| Series ID | Dataset | Title | Coverage | Why it might lead CPI |
|---|---|---|---|---|
| `MGSX` | `LMS` | Unemployment rate, aged 16 and over, seasonally adjusted (%) | Monthly, Feb 1971 to Apr 2026 | Labour market slack. The Phillips curve channel: a slacker labour market should ease wage and price pressure. |
| `KAI9` | `LMS` | AWE whole economy, year on year three month average growth, seasonally adjusted regular pay excluding arrears (%) | Monthly, Mar 2001 to May 2026 | Wage pass through. Nominal pay growth feeds unit labour costs and then consumer prices. |
| `GHIP` | `PPI` | PPI input price index, inputs into production of manufactured products excluding the Climate Change Levy (2015 = 100) | Monthly, Jan 1984 to Jun 2026 | Cost push. Factory input costs move earlier in the supply chain than the shop prices CPI measures. |

Source pages:

* https://www.ons.gov.uk/employmentandlabourmarket/peoplenotinwork/unemployment/timeseries/mgsx/lms
* https://www.ons.gov.uk/employmentandlabourmarket/peopleinwork/earningsandworkinghours/timeseries/kai9/lms
* https://www.ons.gov.uk/economy/inflationandpriceindices/timeseries/ghip/ppi

| Field | Value |
|---|---|
| Licence | Open Government Licence v3.0 |
| Committed file | `data/raw/exog_monthly.csv` |
| Build script | `data/raw/build_exog_csv.py` |

`build_exog_csv.py` downloads each series from the JSON endpoint the ONS exposes at
the `/data` suffix of every time series page, aligns them onto a common monthly index,
and writes the committed CSV.

```bash
python data/raw/build_exog_csv.py
```

Two notes on these series. `KAI9` begins in March 2001, which bounds how far back any
model using the full driver set can be trained. `GHIP` replaced the older `MM22`
producer price series, which the ONS discontinued in 2020; the current data live under
the `PPI` dataset code.

## How the drivers are used

The drivers are lagged by twelve months before they reach any model, so a forecast
made at origin `T` only ever reads driver values from `T` or earlier. See
`src/exog.py` for the mechanism and `tests/test_exog_leakage.py` for the proof.

## Licence acknowledgement

Contains public sector information licensed under the Open Government Licence v3.0.
http://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/
