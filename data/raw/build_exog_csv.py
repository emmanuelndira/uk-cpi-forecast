"""
Build the exogenous driver dataset from ONS time series.

Three monthly UK series that plausibly lead consumer price inflation:

  MGSX (dataset LMS)  Unemployment rate, aged 16 and over, seasonally adjusted (%).
                      Labour market slack. The Phillips curve channel: a slacker
                      labour market should ease wage and price pressure.

  KAI9 (dataset LMS)  AWE whole economy, year on year three month average growth,
                      seasonally adjusted regular pay excluding arrears (%).
                      Wage pass through. Nominal pay growth feeds unit labour costs
                      and then consumer prices.

  GHIP (dataset PPI)  PPI input price index, inputs into production of manufactured
                      products excluding the Climate Change Levy (2015 = 100).
                      Cost push. Factory input costs move earlier in the supply
                      chain than the shop prices that CPI measures.

Licence: Open Government Licence v3.0 for all three series.

The ONS publishes every time series as JSON at the "/data" suffix of its page URL.
This script downloads the three series, aligns them onto a monthly index, and writes
one committed CSV so the pipeline itself never needs network access. Re-running it
against a fresh ONS release is the only manual refresh step.

    python data/raw/build_exog_csv.py

On a network with a TLS inspecting proxy, certificate verification may fail against
the certifi bundle even though the connection is fine. Pass --insecure to skip
verification in that situation only.
"""
from __future__ import annotations

import argparse
import csv
import json
import ssl
import urllib.request
from pathlib import Path

BASE = "https://www.ons.gov.uk"
EARNINGS = f"{BASE}/employmentandlabourmarket/peopleinwork/earningsandworkinghours/timeseries"

SERIES = {
    "unemployment_rate": {
        "id": "MGSX",
        "dataset": "LMS",
        "url": f"{BASE}/employmentandlabourmarket/peoplenotinwork/unemployment/timeseries/mgsx/lms",
        "title": "Unemployment rate (aged 16 and over, seasonally adjusted): %",
    },
    "awe_regular_pay_growth": {
        "id": "KAI9",
        "dataset": "LMS",
        "url": f"{EARNINGS}/kai9/lms",
        "title": (
            "AWE: Whole Economy Year on Year Three Month Average Growth (%): "
            "Seasonally Adjusted Regular Pay Excluding Arrears"
        ),
    },
    "ppi_input_index": {
        "id": "GHIP",
        "dataset": "PPI",
        "url": f"{BASE}/economy/inflationandpriceindices/timeseries/ghip/ppi",
        "title": (
            "PPI INDEX INPUT: C Inputs into production of Manufactured products, "
            "excluding Climate Change Levy (2015 = 100)"
        ),
    },
}

MONTH_NUM = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}


def _fetch(url: str, insecure: bool = False) -> dict:
    """Download one ONS time series as parsed JSON."""
    ctx = ssl.create_default_context()
    if insecure:
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    req = urllib.request.Request(url + "/data", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, context=ctx, timeout=60) as resp:
        return json.load(resp)


def _monthly_points(payload: dict) -> dict[str, float]:
    """Extract {ISO month-start date: value} from an ONS series payload."""
    out: dict[str, float] = {}
    for point in payload.get("months", []):
        year, month_name = point["date"].split()
        raw = point["value"].strip()
        if raw in {"", ".."}:
            continue
        out[f"{int(year)}-{MONTH_NUM[month_name.upper()]:02d}-01"] = float(raw)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the ONS exogenous driver CSV")
    parser.add_argument(
        "--insecure",
        action="store_true",
        help="skip TLS verification (only for networks with an inspecting proxy)",
    )
    args = parser.parse_args()

    columns = list(SERIES)
    frames: dict[str, dict[str, float]] = {}
    for name, meta in SERIES.items():
        payload = _fetch(meta["url"], insecure=args.insecure)
        frames[name] = _monthly_points(payload)
        dates = sorted(frames[name])
        print(f"{meta['id']:5s} {len(dates):4d} obs  {dates[0]} -> {dates[-1]}  "
              f"{meta['title'][:55]}")

    all_dates = sorted(set().union(*(set(v) for v in frames.values())))
    out = Path(__file__).with_name("exog_monthly.csv")
    with out.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date"] + columns)
        for date in all_dates:
            writer.writerow([date] + [frames[c].get(date, "") for c in columns])

    print(f"\nWrote {len(all_dates)} rows to {out.name}")
    print(f"Range: {all_dates[0]} -> {all_dates[-1]}")


if __name__ == "__main__":
    main()
