# Data

Only `store/` is committed to git; everything else can be rebuilt.

- `store/psa_history.csv` — append-only history written by `cropyield psa-pipeline`: one row
  each time a province's quarterly palay or corn figure is new or revised, with the snapshot
  it came from. Rows loaded in the first run hold PSA's figures as they stood that day, so
  revisions are only visible from then on.
- `raw/psa/snapshots/` — PSA's responses exactly as received, one folder per version, never
  rewritten (hashes in `manifest.json`)
- `raw/psa/` — current PSA tables, derived from the newest snapshot that passed every check:
  - `palay_corn_production.csv` — geolocation, croptype, year, period, production_mt
  - `palay_corn_area.csv` — geolocation, croptype, year, period, area_ha
  Covers Region XI, its five provinces and City of Davao; all six croptypes; Q1–Q4 and
  Annual; 1987 to the latest release. Yield = production_mt / area_ha.
- `raw/boundaries/` — geoBoundaries PHL ADM2 GeoJSON (downloaded by the pipeline)
- `interim/` — cleaned and clipped intermediates, chunk cache, and `psa_checks.csv`, the log
  of every pipeline check
- `processed/` — model-ready feature tables
