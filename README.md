# AniSight: rice and corn yield forecasts for the Davao Region

**Live site:** https://anisight-app.vercel.app ·
**How I built it:** [case study](https://anisight-app.vercel.app/case-study.html)

[![AniSight map page: forecast areas on a map beside each area's yield estimate and 80% range](docs/screenshot.png)](https://anisight-app.vercel.app)

## Question
Can we estimate a province's rice (palay) and corn yield before the Philippine Statistics
Authority (PSA) publishes it, and say honestly how sure we are?

## Data
- **Used in the forecast:** PSA's quarterly production and harvested area, 1987 to Q3 2026,
  for five provinces and Davao City. Yield is production divided by area.
- **Tested, then left out:** MODIS and Sentinel-2 satellite greenness, and ERA5 rainfall.
  None of the 28 model runs using them clearly beat a simple average with a trend, and 22
  were clearly worse. The site shows them as background only.

A [data pipeline](docs/RUNBOOK.md#psa-data-pipeline) keeps every PSA version it downloads
and stores nothing if a check fails.

## Method
The forecast blends two simple estimates: the same quarter last year, and the area's
long-run average with a trend. The 80% range comes from the model's own past errors.

Every test year from 2012 to 2026 is predicted using earlier years only. As a leakage check,
I scrambled all data from the test year onwards: 0 of 618 predictions changed.

## Baseline comparison
Average error in tonnes per hectare (lower is better), on quarters where the area has at
least 3 of the previous 5 years of data:

| | Palay 2012–2026 | Palay 2021–2026 | Corn 2012–2026 | Corn 2021–2026 |
|---|---|---|---|---|
| **AniSight** | **0.228** | **0.181** | **0.154** | 0.123 |
| Same quarter last year | 0.254 | 0.193 | 0.167 | **0.116** |
| Average of previous 5 years | 0.231 | 0.210 | 0.172 | 0.142 |
| Average of all earlier years | 0.287 | 0.273 | 0.216 | 0.239 |
| Quarters tested | 265 | 93 | 265 | 93 |

- **Against last year's yield:** clearly better for palay over all years. For corn, and for
  both crops since 2021, there is no clear difference.
- **Against the 5-year average:** no clear difference over all years, better since 2021.
- **Against the all-years average:** clearly better throughout.

## Results
- **Typical error**, on all 309 test quarters per crop: 6.7% for palay and 10.5% for corn.
- **80% range**, 2015–2026: it held PSA's figure in 82% of palay quarters (203 of 249) and
  84% of corn quarters (210 of 249).

## Where it fails
- **Sudden shocks.** It uses past yields only, so it cannot see this season's typhoons,
  drought or pests. In the worst years the range held 12 of 20 palay quarters (2016) and 11
  of 20 corn quarters (2015).
- **Some areas.** The palay range held 71% of the time in Davao Occidental and 64% in Davao
  del Sur, though with few quarters to judge by.
- **Total production.** That range assumes last year's harvested area and held only 56% of
  the time for palay and 69% for corn.
- **Hindsight.** I chose the blend after seeing the test years. The clean test is still
  open: 12 forecasts for Q4 2026, logged on 26 November 2026, before PSA's release.

## What decision it supports
It gives a provincial agriculture planner an early yield figure to plan with, and helps them
choose which areas to check first when field reports fall outside the range. It is not
suited to insurance payouts, single farms or commitments on total production.

## Run it
Needs Python 3.11 or newer. This downloads the PSA data and rebuilds the comparison and
range results above:
```bash
python -m pip install -e . pandas pyarrow pyyaml requests typer scikit-learn
cropyield psa-pipeline
cropyield baseline-check    # reports/baseline_check.md
cropyield range-check       # reports/range_check.md
python -m http.server -d app 8000    # the site, at http://localhost:8000
```
The satellite tests need the full setup and long downloads: see the
[runbook](docs/RUNBOOK.md), which also covers quarterly updates and deployment. Their results
are in [reports/phase2_results.md](reports/phase2_results.md).
