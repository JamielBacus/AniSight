# Satellite Crop Yield Estimator — Mindanao

Province-level rice (palay) and corn yield estimation for Davao Region from MODIS and
Sentinel-2 vegetation indices, validated against PSA statistics.

## Setup
```bash
conda env create -f environment.yml
conda activate cropyield
pytest
```
### Fresh clone: rebuild the git-ignored model files
`data/processed/` and `models/*.joblib` are not in git. After building the data
(`cropyield boundaries`, `ground-truth`, `modis`, `rainfall`, `features`; see the
runbook below), rebuild the out-of-fold predictions and the model bundles from the
frozen recipes before `forecast`, `score` or `export`:
```bash
conda run -n cropyield cropyield predictions
```
This does not re-run model selection and does not touch `reports/selection.csv` or
`reports/experiments.csv`.

## Data you download manually
PSA OpenSTAT exports for palay and corn (production, area harvested, by province and
quarter) go into `data/raw/psa/`. See `data/README.md`.

## Roadmap
1. **Phase 1, data pipeline** — `.kiro/specs/phase-1-data-pipeline/`
2. **Phase 2, modeling** — baselines, seasonal features, time-based validation
3. **Phase 3, demo** — map + per-province forecast web app

## Live site
AniSight: `https://anisight-app.vercel.app` (fill in after the first deploy).

The site is the static folder `app/`. It reads only `app/data/*.json`, which
`cropyield export` writes.
- `index.html`: map of the B3 yield forecast per reporting unit (palay or corn, any
  quarter) as % vs the last 5 years' average for that unit and quarter, plus a province panel with
  history, the latest forecast with its 80% range, and rainfall/greenness conditions
  vs normal (context, not used in the forecast).
- `findings.html`: Phase 2 results. Satellite and rainfall features did not beat the
  baselines; selection table and caveats.
- `accuracy.html`: each logged forecast against the PSA figure once PSA publishes it
  ("awaiting PSA release" until then).
- `about.html`: data sources, licences and attribution.

Preview locally with `python -m http.server -d app 8000` and open http://localhost:8000.

## Quarterly update runbook
Run from the repo root. The model recipes are frozen (Phase 2 selection, B3 for both
crops); do **not** run `cropyield select` each quarter. Re-running it re-does model
selection after seeing new results, which resets the live test. `cropyield predictions`
(step 4) refits the frozen recipes on the new data instead.

1. **When PSA publishes a new quarter**, load it:
   ```bash
   conda run -n cropyield python -m cropyield.download_psa
   conda run -n cropyield cropyield ground-truth
   ```
2. **Refresh context data (optional, long downloads).** First set `dates.end` in
   `configs/pipeline.yaml` to the last day of the newest quarter. All three resume from
   their caches under `data/interim/`, so re-running after an interruption is safe.
   ```bash
   conda run -n cropyield cropyield modis
   conda run -n cropyield cropyield sentinel2
   conda run -n cropyield cropyield rainfall
   ```
3. **Rebuild the feature table.** `score` and `forecast` read
   `data/processed/features.parquet`, so this is needed even if step 2 was skipped.
   ```bash
   conda run -n cropyield cropyield features
   ```
4. **Rebuild predictions and model bundles from the frozen recipes**, so the site's
   history and the bundles include the new release (no model selection):
   ```bash
   conda run -n cropyield cropyield predictions
   ```
5. **Score earlier forecasts** against the new release:
   ```bash
   conda run -n cropyield cropyield score
   ```
   The first `score` run that sees a PSA quarter stamps its "first seen" values in
   `reports/psa_first_seen.csv` permanently. Run it only after step 1 has loaded the
   release, and before forecasting the next quarter.
6. **After the next quarter ends** (before PSA publishes it), log the forecast:
   ```bash
   conda run -n cropyield cropyield forecast --quarter 2027Q1   # the quarter just ended
   ```
   The command refuses quarters PSA has already published. `--backfill` overrides this
   and marks the rows as backfill; they are never counted in live accuracy.
   A forecast for a quarter in year Y is fitted on PSA history through (Y-1)Q4 (the
   back-test rule, so the 80% ranges stay calibrated); it is logged as
   `history_last_year` and shown on the site.
7. **Export the site data and check it:**
   ```bash
   conda run -n cropyield cropyield export
   conda run -n cropyield python -m pytest -q
   node --test 'app/tests/*.test.mjs'
   du -ch app/data/* | tail -1        # must stay under 1.5 MB
   ```
8. **Publish:** commit the updated `reports/` and `app/` files and push to `main`.
   Vercel redeploys on every push.
   ```bash
   git add reports/ app/
   git commit -m "Data update: PSA <quarter>, forecast <next quarter>"
   git push
   ```

## Deploying on Vercel
One-time setup in the Vercel dashboard. No environment variables, secrets or build step
are needed. `app/vercel.json` sets cache and security headers.
1. On https://vercel.com/new, connect GitHub and import `JamielBacus/AniSight`.
2. On the configure page, set **Root Directory** to `app`.
3. Set **Framework Preset** to **Other**.
4. Under **Build and Output Settings**, leave **Build Command** empty (no build step),
   leave **Output Directory** at the default (`.`, the root directory, because `app/`
   has no `public/` folder), and leave **Install Command** empty (no `package.json`).
5. Add no environment variables. Click **Deploy**.
6. Copy the production URL into "Live site" above.

After that, every push to `main` deploys to production and other branches get preview
URLs. `app/data/` is committed; it is outside the git-ignored top-level `data/` folder.

## Working with Kiro
- Steering: `.kiro/steering/` (product, tech, structure always load; ml-rules loads for model code)
- Subagents: `.kiro/agents/` — satellite-data, ground-truth, modeler, critic
- Open `tasks.md` in the Phase 1 spec and click **Start task** on each item.
