"""Baseline check: does the shipped model (B3) beat simple rules, and is the test leak-free?

Needs only the two PSA CSVs (`python -m cropyield.download_psa`), so anyone can rerun it
without the satellite downloads. It never writes to `reports/selection.csv`,
`reports/experiments.csv` or the app, and it lives outside `cropyield.models` so the
frozen forecast code (and the `code_hash` logged with each forecast) does not change.

Models compared, all with the same rolling-origin folds (train on years < Y, test on Y):
- B3    the shipped model: mean of B0 and B2 in log-yield
- B0    same quarter last year
- AVG5  average yield of the same quarter over the previous 5 years (added here)
- B1    average of the same quarter over all earlier years since 2002
- B2    B1 plus a per-crop trend

Leakage checks:
1. Future-data test. For each test year Y, every raw PSA value from year Y onwards is
   scrambled, the table is rebuilt from the raw files, and year Y is predicted again. The
   predictions must not move. As a control, scrambling year Y-1 as well must move them;
   otherwise the test could not detect a leak.
2. Pick-as-you-go test. B3 was chosen after seeing results for these same years. Here the
   model for year Y is picked using only errors from test years before Y.
3. Rows whose reporting unit did not exist one quarter earlier are counted, because a live
   forecast could not have known about the regrouping.

Usage:
    python -m cropyield.download_psa
    python -m cropyield.baseline_check       # writes reports/baseline_check.csv and .md
"""
from __future__ import annotations

import argparse
import json
import tempfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from cropyield.config import DEFAULT_CONFIG_DIR, Config, load_config
from cropyield.ground_truth import AREA_CSV, PRODUCTION_CSV, load_psa
from cropyield.models.baselines import (GROUP, PRED_NAME, B0B2Blend, MeanPlusTrend,
                                        SameQuarterLastYear, UnitQuarterMean)
from cropyield.models.data import era_rows, prepare_modeling_table
from cropyield.models.evaluate import bootstrap_mae_diff, cross_validate, metrics

ERA = "modis"  # the era that decided model selection: rows from 2002, tests from 2012
SHIPPED = "B3"
LABELS = {
    "B3": "AniSight (B3)",
    "B0": "Same quarter last year",
    "AVG5": "Average of previous 5 years",
    "B1": "Average of all prior years",
    "B2": "All-years average + trend",
}
MIN_PICK_YEARS = 3  # earlier test years needed before a model can be picked


class FiveYearMean:
    """AVG5: mean yield (t/ha) of the same unit, crop and quarter over years Y-5..Y-1.

    Same definition as `normal_5y` in the app: at least `min_years` of the 5 years must
    exist. Otherwise it falls back to B1, like B0 does (`fallback_mask` marks the rows).
    Learns only from the rows passed to `fit`.
    """

    def __init__(self, years: int = 5, min_years: int = 3):
        self.years, self.min_years = years, min_years

    def fit(self, train_df: pd.DataFrame) -> FiveYearMean:
        self.b1_ = UnitQuarterMean().fit(train_df)
        d = train_df[[*GROUP, "year", "log_yield"]].astype({"year": "int64"})
        self.history_ = np.exp(d.set_index([*GROUP, "year"])["log_yield"].astype(float))
        return self

    def _window(self, df: pd.DataFrame) -> np.ndarray:
        cols = []
        for lag in range(1, self.years + 1):
            key = df[GROUP].assign(year=df["year"].astype("int64") - lag)
            cols.append(self.history_.reindex(pd.MultiIndex.from_frame(key)).to_numpy(float))
        return np.column_stack(cols)

    def fallback_mask(self, df: pd.DataFrame) -> pd.Series:
        n = np.isfinite(self._window(df)).sum(axis=1)
        return pd.Series(n < self.min_years, index=df.index)

    def predict(self, df: pd.DataFrame) -> pd.Series:
        w = self._window(df)
        ok = np.isfinite(w)
        n = ok.sum(axis=1)
        pred = self.b1_.predict(df).to_numpy(copy=True)
        use = n >= self.min_years
        pred[use] = np.log(np.where(ok, w, 0.0).sum(axis=1)[use] / n[use])
        return pd.Series(pred, index=df.index, name=PRED_NAME)


MODELS = {"B3": B0B2Blend, "B0": SameQuarterLastYear, "AVG5": FiveYearMean,
          "B1": UnitQuarterMean, "B2": MeanPlusTrend}


# --- data --------------------------------------------------------------------------

def psa_table(psa_dir: Path, cfg: Config) -> pd.DataFrame:
    """Modeling table built from the raw PSA CSVs only (no satellite features)."""
    gt = load_psa(psa_dir, cfg)
    reported = ~gt["quality_flag"].str.split(";").map(lambda f: "not_reported" in f)
    return prepare_modeling_table(gt.loc[reported])


def psa_updated(psa_dir: Path) -> str | None:
    """PSA's own "updated" stamp from the saved raw response, if it is there."""
    path = Path(psa_dir) / "_raw_production_response.json"
    if not path.exists():
        return None
    ds = json.loads(path.read_bytes().decode("utf-8-sig"))
    return ds.get("dataset", ds).get("updated")


def out_of_fold(table: pd.DataFrame, cfg: Config) -> dict[str, pd.DataFrame]:
    """Rolling-origin predictions of every model in MODELS on the same rows."""
    return {k: cross_validate(m, table, ERA, cfg.pipeline.eras) for k, m in MODELS.items()}


def full_history_mask(table: pd.DataFrame, oof: pd.DataFrame) -> pd.Series:
    """True for test rows where AVG5 is a real 5-year average, not its fallback."""
    return ~FiveYearMean().fit(table).fallback_mask(oof)


# --- accuracy ----------------------------------------------------------------------

def verdict(lo: float, hi: float) -> str:
    """What the 95% CI of MAE(B3) - MAE(baseline) supports."""
    if hi < 0:
        return "AniSight better"
    if lo > 0:
        return "AniSight worse"
    return "no clear difference"


def comparison(oofs: Mapping[str, pd.DataFrame], history_ok: pd.Series, recent_from: int,
               seed: int) -> pd.DataFrame:
    """MAE, MAPE and B3-minus-baseline differences by crop, row set and period.

    Row sets: "all" test rows, and "same_5y" (only rows that have a real 5-year average,
    the fair set for AVG5). CIs are paired bootstraps over whole test years.
    """
    ship = oofs[SHIPPED]
    year = ship["year"]
    periods = {f"{year.min()}-{year.max()}": year.notna(),
               f"{year.min()}-{recent_from - 1}": year < recent_from,
               f"{recent_from}-{year.max()}": year >= recent_from}
    rows = []
    for crop in sorted(ship["crop"].unique(), reverse=True):  # palay first
        for rowset, keep in (("all", year.notna()), ("same_5y", history_ok)):
            for period, in_period in periods.items():
                sel = (ship["crop"] == crop) & keep & in_period
                if not sel.any():
                    continue
                for name, oof in oofs.items():
                    m = metrics(oof.loc[sel]).iloc[0]
                    row = {"crop": crop, "rows": rowset, "period": period, "model": name,
                           "n": int(m["n"]), "n_years": int(year[sel].nunique()),
                           "mae": m["mae"], "mape": m["mape"]}
                    if name != SHIPPED:
                        b = bootstrap_mae_diff(ship.loc[sel], oof.loc[sel], seed=seed)
                        row.update(b3_minus_model=b.diff, ci_low=b.ci_low,
                                   ci_high=b.ci_high, verdict=verdict(b.ci_low, b.ci_high))
                    rows.append(row)
    return pd.DataFrame(rows)


def by_year(oofs: Mapping[str, pd.DataFrame], crop: str) -> pd.DataFrame:
    """MAE per test year (index) and model (columns) for one crop."""
    out = {}
    for name, oof in oofs.items():
        g = oof.loc[oof["crop"] == crop]
        out[name] = (g["pred_yield_t_ha"] - g["yield_t_ha"]).abs().groupby(g["year"]).mean()
    return pd.DataFrame(out)


# --- leakage -----------------------------------------------------------------------

def scramble(psa_dir: Path, out_dir: Path, from_year: int, seed: int) -> Path:
    """Copy the PSA CSVs with every value from `from_year` onwards scaled at random."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for name, col in ((PRODUCTION_CSV, "production_mt"), (AREA_CSV, "area_ha")):
        d = pd.read_csv(Path(psa_dir) / name)
        late = d["year"] >= from_year
        d[col] = d[col].astype(float)
        d.loc[late, col] *= rng.uniform(0.3, 3.0, size=int(late.sum()))
        d.to_csv(out_dir / name, index=False)
    return out_dir


def _predict_year(table: pd.DataFrame, year: int, cfg: Config) -> dict[str, pd.Series]:
    d = era_rows(table, ERA, cfg.pipeline.eras)
    train, test = d.loc[d["year"] < year], d.loc[d["year"] == year]
    keys = pd.MultiIndex.from_frame(test[GROUP])
    x = test[[*GROUP, "year"]]
    return {k: pd.Series(m().fit(train).predict(x).to_numpy(), index=keys)
            for k, m in MODELS.items()}


def future_data_test(psa_dir: Path, cfg: Config, years: list[int]) -> pd.DataFrame:
    """Share of predictions that move when unavailable (and available) data is scrambled.

    Runs from the raw CSVs so cleaning and flagging are covered too. One row per model:
    `n` predictions, `moved_future` (years >= Y scrambled; must be 0) and `moved_control`
    (years >= Y-1 scrambled; must be above 0).
    """
    base = psa_table(psa_dir, cfg)
    tally = {k: {"model": k, "n": 0, "moved_future": 0, "moved_control": 0} for k in MODELS}
    with tempfile.TemporaryDirectory() as tmp:
        for y in years:
            ref = _predict_year(base, y, cfg)
            for column, start in (("moved_future", y), ("moved_control", y - 1)):
                raw = scramble(psa_dir, Path(tmp) / f"{column}_{y}", start, seed=y)
                new = _predict_year(psa_table(raw, cfg), y, cfg)
                for k in MODELS:
                    same = np.isclose(new[k].reindex(ref[k].index), ref[k], rtol=0, atol=1e-12)
                    tally[k][column] += int((~same).sum())
            for k in MODELS:
                tally[k]["n"] += len(ref[k])
    return pd.DataFrame(tally.values())


def pick_as_you_go(oofs: Mapping[str, pd.DataFrame], crop: str,
                   min_years: int = MIN_PICK_YEARS) -> tuple[pd.DataFrame, dict[int, str]]:
    """Pick the lowest-MAE model for each year Y from test years < Y, then score it on Y.

    Returns (MAE table on the scored years for the picking rule and each fixed model,
    {year: picked model}).
    """
    sub = {k: o.loc[o["crop"] == crop] for k, o in oofs.items()}
    err = pd.DataFrame({k: (o["pred_yield_t_ha"] - o["yield_t_ha"]).abs()
                        for k, o in sub.items()})
    year = sub[SHIPPED]["year"]
    years = sorted(int(y) for y in year.unique())
    picks = {y: str(err.loc[year < y].mean().idxmin()) for y in years[min_years:]}
    scored = year.isin(list(picks))
    picked = pd.concat([err.loc[year == y, m] for y, m in picks.items()])
    rows = [{"model": "picked", "n": len(picked), "mae": float(picked.mean())}]
    rows += [{"model": k, "n": int(scored.sum()), "mae": float(err.loc[scored, k].mean())}
             for k in err]
    return pd.DataFrame(rows), picks


def new_unit_rows(table: pd.DataFrame, oof: pd.DataFrame) -> int:
    """Test rows whose reporting unit was absent from the previous quarter's PSA data."""
    q = table["year"] * 4 + table["quarter"]
    known = set(zip(table["reporting_unit"], table["crop"], q))
    prev = oof["year"] * 4 + oof["quarter"] - 1
    return sum((u, c, p) not in known
               for u, c, p in zip(oof["reporting_unit"], oof["crop"], prev))


# --- report ------------------------------------------------------------------------

CROP_NAMES = {"palay": "Rice (palay)", "corn": "Corn"}


def _comparison_md(t: pd.DataFrame) -> list[str]:
    lines = ["| model | test points | MAE t/ha | MAPE % | AniSight minus model [95% CI] | "
             "reading |", "|---|---|---|---|---|---|"]
    for r in t.itertuples():
        if r.model == SHIPPED:
            diff, read = "", ""
        else:
            diff = f"{r.b3_minus_model:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]"
            read = r.verdict
        lines.append(f"| {LABELS[r.model]} | {r.n} | {r.mae:.3f} | {r.mape:.1f} | {diff} | "
                     f"{read} |")
    return lines


def build_report(comp: pd.DataFrame, yearly: Mapping[str, pd.DataFrame],
                 leak: pd.DataFrame,
                 picks: Mapping[str, tuple[pd.DataFrame, dict[int, str]]],
                 n_new_units: int, latest: str, updated: str | None) -> str:
    """Markdown report; every number comes from the arguments."""
    lines = [
        "# Baseline and leakage check", "",
        "Generated by `python -m cropyield.baseline_check` from the PSA CSVs only. "
        f"Latest PSA quarter: {latest}. PSA table last updated: {updated or 'not recorded'}.",
        "",
        "AniSight's shipped model (B3) uses past PSA yields only, no satellite data. Each "
        "test year is predicted from earlier years. Negative differences mean AniSight has "
        "the smaller error. Confidence intervals resample whole test years, so periods with "
        "few years give rough intervals. The recent period starts at the first Sentinel-2 test "
        "year already set in `configs/pipeline.yaml`, so it was not picked to suit the result.", ""]
    periods = list(dict.fromkeys(comp["period"]))
    for crop, yr in yearly.items():
        lines += [f"## {CROP_NAMES.get(crop, crop)}", ""]
        for rowset, title in (("all", "all test rows"),
                              ("same_5y", "only rows with at least 3 of the previous 5 years")):
            for period in periods:
                t = comp[(comp["crop"] == crop) & (comp["rows"] == rowset)
                         & (comp["period"] == period)]
                if len(t):
                    lines += [f"### {period}, {title}", "", *_comparison_md(t), ""]
        cols = [c for c in LABELS if c in yr]
        wins = {c: int((yr[SHIPPED] < yr[c]).sum()) for c in cols if c != SHIPPED}
        lines += ["### MAE by test year (all rows)", "",
                  "| year | " + " | ".join(LABELS[c] for c in cols) + " |",
                  "|---" * (len(cols) + 1) + "|"]
        lines += [f"| {y} | " + " | ".join(f"{r[c]:.3f}" for c in cols) + " |"
                  for y, r in yr.iterrows()]
        lines += ["", f"Years AniSight had the smaller error, of {len(yr)}: "
                  + "; ".join(f"{n} vs {LABELS[c].lower()}" for c, n in wins.items()) + ".", ""]
    lines += [
        "On \"all test rows\", a rule that lacks the history it needs falls back to a longer "
        "or wider average, so the 5-year average is best judged on the second set of tables.", "",
        "## Leakage check", "",
        "### 1. Do predictions use data from the future?", "",
        "For each test year Y, all raw PSA values from year Y onwards were scrambled and year Y "
        "was predicted again. The control also scrambles year Y-1, which the rules may use.", "",
        "| model | predictions | moved when the future was scrambled (must be 0) | "
        "moved in the control (must be above 0) |", "|---|---|---|---|"]
    lines += [f"| {LABELS[r.model]} | {r.n} | {r.moved_future} | {r.moved_control} |"
              for r in leak.itertuples()]
    passed = bool((leak["moved_future"] == 0).all() and (leak["moved_control"] > 0).all())
    lines += ["", f"Result: **{'pass' if passed else 'FAIL'}**.", "",
              "### 2. Was the model chosen using the test years?", "",
              "Yes: B3 was chosen after its results on these years were known. This table "
              "picks a model for each year using only earlier test years, then scores it.", "",
              "| crop | rule | test points | MAE t/ha |", "|---|---|---|---|"]
    for crop, (t, _) in picks.items():
        lines += [f"| {crop} | {'Picked each year from earlier results' if r.model == 'picked' else 'Always ' + LABELS[r.model]} "
                  f"| {r.n} | {r.mae:.3f} |" for r in t.itertuples()]
    lines += [""]
    for crop, (_, p) in picks.items():
        lines.append(f"- {crop} picks: " + ", ".join(f"{y} {m}" for y, m in p.items()))
    lines += ["", "The list of candidates, including the B3 blend itself, was still written "
              "with hindsight, so only forecasts logged before a PSA release are a clean test.",
              "", "### 3. Known gaps between the back-test and a live forecast", "",
              "- **Revised figures.** The back-test uses PSA's figures as they stand today. A "
              "live forecast uses the figures published at that time, which PSA may later "
              "revise. The size of this effect is not measured here, because earlier versions "
              "of the PSA table were not kept.",
              f"- **Regrouped areas.** {n_new_units} test rows belong to an area that PSA did not "
              "report separately in the quarter before. A live forecast would not have known "
              "about the new grouping.",
              "- **Outlier flag.** It is computed from all years, including later ones. It is "
              "not used to train, predict or drop rows here; it only affects the \"no "
              "outliers\" columns in other reports.",
              "- **Timing.** A forecast for year Y uses PSA data through Q4 of year Y-1, even "
              "when newer quarters are out. That is stricter than necessary, not a leak.", ""]
    return "\n".join(lines)


def run(cfg: Config, psa_dir: Path | None = None,
        out_dir: Path | None = None) -> tuple[Path, Path, bool]:
    """Run every check; write `baseline_check.csv` and `.md`. Returns paths and pass/fail."""
    psa_dir = Path(psa_dir or cfg.pipeline.paths.raw / "psa")
    out_dir = Path(out_dir or cfg.pipeline.paths.reports)
    table = psa_table(psa_dir, cfg)
    oofs = out_of_fold(table, cfg)
    ship = oofs[SHIPPED]
    # Start of "recent": the first test year of the existing Sentinel-2 era in
    # pipeline.yaml, so the cut-off was fixed before this check was written.
    recent = cfg.pipeline.eras["s2"].first_test_year
    comp = comparison(oofs, full_history_mask(table, ship), recent, cfg.pipeline.random_seed)
    crops = list(dict.fromkeys(comp["crop"]))
    leak = future_data_test(psa_dir, cfg, sorted(int(y) for y in ship["year"].unique()))
    last = table.sort_values(["year", "quarter"]).iloc[-1]
    text = build_report(comp, {c: by_year(oofs, c) for c in crops}, leak,
                        {c: pick_as_you_go(oofs, c) for c in crops},
                        new_unit_rows(table, ship),
                        f"{int(last['year'])} Q{int(last['quarter'])}", psa_updated(psa_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    csv, md = out_dir / "baseline_check.csv", out_dir / "baseline_check.md"
    comp.to_csv(csv, index=False, float_format="%.6f", lineterminator="\n")
    md.write_text(text, encoding="utf-8", newline="\n")
    ok = bool((leak["moved_future"] == 0).all() and (leak["moved_control"] > 0).all())
    return csv, md, ok


def main(argv: list[str] | None = None) -> None:
    """Compare the shipped model with simple baselines and run the leakage checks."""
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--config-dir", default=str(DEFAULT_CONFIG_DIR),
                    help="folder with pipeline.yaml and provinces.yaml (default: repo configs/)")
    ap.add_argument("--psa-dir", type=Path, help="folder with the PSA CSVs (default: data/raw/psa)")
    ap.add_argument("--out-dir", type=Path, help="output folder (default: reports/)")
    args = ap.parse_args(argv)
    csv, md, ok = run(load_config(args.config_dir), args.psa_dir, args.out_dir)
    print(f"wrote {csv} and {md}; leakage test: {'pass' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
