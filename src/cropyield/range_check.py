"""Range check: how often do the 80% yield ranges hold PSA's figure, and is there a better method?

The shipped range takes the model's own errors on earlier test years, per crop, and cuts off
the lowest and highest 10% (`select.earlier_fold_intervals`). That suits the amount of data:
about 40 errors per crop and year are enough to place a 10% cut-off for a crop, but one area
has only four per year. This module tests that choice against three alternatives and
measures coverage by period, area and year. For test year Y every method sees only errors
from years before Y.

Needs only the PSA CSVs (`cropyield psa-pipeline`). It does not change any forecast, the
range method or the live-test log.

Usage:
    cropyield range-check     # reports/range_check.csv and .md, app/data/ranges.json
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cropyield.baseline_check import CROP_NAMES, ERA, SHIPPED, psa_table, psa_updated
from cropyield.config import DEFAULT_CONFIG_DIR, Config, load_config
from cropyield.models.baselines import B0B2Blend
from cropyield.models.evaluate import cross_validate
from cropyield.models.select import MIN_INTERVAL_YEARS, earlier_fold_intervals

TARGET = 0.80
MISS = 1 - TARGET
LOW_COVERAGE = 0.75     # below this an area is marked "below target"
SHRINK_ROWS = 20        # "area_scaled": an area's own error size gets weight n / (n + 20)
MIN_AREA_ROWS = 10      # "area_own": fewer earlier errors than this uses the whole crop
N_BOOT = 2000

METHODS = {
    "shipped": "One range per crop (shipped)",
    "symmetric": "One range per crop, same distance up and down",
    "area_scaled": "One range per crop, scaled by each area's usual error",
    "area_own": "Each area's own errors only",
}


# --- methods ------------------------------------------------------------------------

def conformal_quantile(scores: np.ndarray) -> float:
    """Score that covers TARGET of new cases, with the small-sample (n + 1) correction."""
    s = np.sort(np.asarray(scores, dtype=float))
    k = int(np.ceil((len(s) + 1) * TARGET))
    return float(s[min(k, len(s)) - 1])


def _symmetric(prior: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    return np.full(len(test), conformal_quantile(prior["resid"].abs()))


def _area_scaled(prior: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    err = prior["resid"].abs()
    crop_mean = err.mean()
    g = err.groupby(prior["reporting_unit"])
    # each earlier error is scaled by the area's other errors, never by itself
    others = (g.transform("sum") - err + SHRINK_ROWS * crop_mean) / (
        g.transform("count") - 1 + SHRINK_ROWS)
    size = (g.sum() + SHRINK_ROWS * crop_mean) / (g.count() + SHRINK_ROWS)
    return conformal_quantile(err / others) * test["reporting_unit"].map(size).fillna(
        crop_mean).to_numpy(float)


def _area_own(prior: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    err = prior["resid"].abs()
    whole = conformal_quantile(err)
    own = {u: conformal_quantile(e) if len(e) >= MIN_AREA_ROWS else whole
           for u, e in err.groupby(prior["reporting_unit"])}
    return test["reporting_unit"].map(own).fillna(whole).to_numpy(float)


# half-width in log-yield for the rows of one crop and test year
ALTERNATIVES: dict[str, Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]] = {
    "symmetric": _symmetric, "area_scaled": _area_scaled, "area_own": _area_own}


def ranges(oof: pd.DataFrame) -> pd.DataFrame:
    """Range of every method for every test row that has one (long table).

    Columns: method, crop, reporting_unit, year, quarter, actual, lo, hi, inside, width and
    score. The score is the interval score: width plus a penalty of 2 / 0.2 times the miss
    distance, so narrow ranges win only if they still hold. Lower is better.
    """
    o = oof.assign(resid=oof["log_yield"] - oof["pred_log_yield"])
    shipped = earlier_fold_intervals(o)
    bounds = {"shipped": shipped[["pred_lo_log", "pred_hi_log"]].dropna().to_numpy()}
    rows = o.loc[shipped["pred_lo_log"].notna()]
    for name, half_width in ALTERNATIVES.items():
        w = pd.Series(np.nan, index=rows.index)
        for (crop, year), test in rows.groupby(["crop", "year"]):
            w[test.index] = half_width(o[(o["crop"] == crop) & (o["year"] < year)], test)
        p = rows["pred_log_yield"].to_numpy()
        bounds[name] = np.column_stack([p - w, p + w])
    out = []
    for name, b in bounds.items():
        lo, hi = np.exp(b[:, 0]), np.exp(b[:, 1])
        y = rows["yield_t_ha"].to_numpy(float)
        out.append(pd.DataFrame({
            "method": name, "crop": rows["crop"], "reporting_unit": rows["reporting_unit"],
            "year": rows["year"].astype(int), "quarter": rows["quarter"].astype(int),
            "actual": y, "lo": lo, "hi": hi, "inside": (y >= lo) & (y <= hi), "width": hi - lo,
            "score": hi - lo + 2 / MISS * (np.clip(lo - y, 0, None) + np.clip(y - hi, 0, None))}))
    return pd.concat(out, ignore_index=True)


# --- measurements --------------------------------------------------------------------

def coverage(r: pd.DataFrame, recent_from: int) -> pd.DataFrame:
    """Shipped range: quarters tested and held, by crop and scope (all, period, area, year)."""
    d = r[r["method"] == "shipped"]
    first, last = d["year"].min(), d["year"].max()
    scopes = {"all": pd.Series(f"{first}-{last}", index=d.index),
              "period": pd.Series(np.where(d["year"] < recent_from, f"{first}-{recent_from - 1}",
                                           f"{recent_from}-{last}"), index=d.index),
              "area": d["reporting_unit"], "year": d["year"].astype(str)}
    parts = []
    for scope, key in scopes.items():
        t = d.groupby(["crop", key.rename("group")]).agg(
            tested=("inside", "size"), held=("inside", "sum"),
            mean_width_t_ha=("width", "mean")).reset_index()
        parts.append(t.assign(scope=scope))
    out = pd.concat(parts, ignore_index=True)
    out["coverage"] = out["held"] / out["tested"]
    return out[["crop", "scope", "group", "tested", "held", "coverage", "mean_width_t_ha"]]


def compare_methods(r: pd.DataFrame, recent_from: int, seed: int) -> pd.DataFrame:
    """Coverage, width and score per crop, period and method, with the score difference to
    the shipped method and its 95% bootstrap interval (whole test years resampled)."""
    rng = np.random.default_rng(seed)
    first, last = r["year"].min(), r["year"].max()
    periods = {f"{first}-{recent_from - 1}": r["year"] < recent_from,
               f"{recent_from}-{last}": r["year"] >= recent_from}
    rows = []
    for (crop, period) in [(c, p) for c in sorted(r["crop"].unique(), reverse=True)
                           for p in periods]:
        d = r[(r["crop"] == crop) & periods[period]]
        if d.empty:
            continue
        by_year = d.pivot_table(index="year", columns="method", values="score", aggfunc="sum")
        n = d[d["method"] == "shipped"].groupby("year").size().to_numpy()
        draw = rng.integers(0, len(n), size=(N_BOOT, len(n)))
        for m in METHODS:
            g = d[d["method"] == m]
            gap = (by_year[m] - by_year["shipped"]).to_numpy()
            lo, hi = np.quantile(gap[draw].sum(axis=1) / n[draw].sum(axis=1), [0.025, 0.975])
            rows.append({"crop": crop, "period": period, "method": m, "tested": len(g),
                         "coverage": g["inside"].mean(), "mean_width_t_ha": g["width"].mean(),
                         "score": g["score"].mean(), "score_vs_shipped": gap.sum() / n.sum(),
                         "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


# --- app data -------------------------------------------------------------------------

def app_json(cov: pd.DataFrame, through: str, updated: str | None) -> dict[str, Any]:
    """`app/data/ranges.json`: coverage counts and known limits per crop."""
    crops = {}

    def counts(x: pd.Series) -> dict[str, Any]:
        return {"tested": int(x["tested"]), "held": int(x["held"]),
                "share": round(float(x["coverage"]), 4)}

    for crop, c in cov.groupby("crop"):
        by = {s: g for s, g in c.groupby("scope")}
        worst = by["year"].sort_values(["coverage", "group"]).iloc[0]
        recent = by["period"].iloc[-1]
        crops[str(crop)] = {
            **counts(by["all"].iloc[0]),
            "recent": {"years": recent["group"], **counts(recent)},
            "areas": {a["group"]: {**counts(a), "below_target": bool(a["coverage"] < LOW_COVERAGE)}
                      for _, a in by["area"].iterrows()},
            "limits": [
                "The forecast uses past PSA yields only. It cannot see this season's typhoons, "
                "drought, pests or disease.",
                "It can miss many areas in the same bad year. In the worst test year "
                f"({worst['group']}) the range held {worst['held']} of {worst['tested']} "
                "quarters.",
                "Every area gets the same percentage range for a crop, so it fits some areas "
                "better than others.",
                "The range is for yield, not total production, and PSA may later revise the "
                "figures it is based on."]}
    years = cov.loc[cov["scope"] == "all", "group"].iloc[0]
    return {"target": TARGET, "years": years,
            "psa_data_through": through, "psa_updated": updated,
            "method": "The range comes from the model's own errors on earlier test years: for "
                      "each crop, the lowest and highest 10% of past errors are cut off and "
                      "the rest sets the range.",
            "crops": crops}


def build(table: pd.DataFrame, cfg: Config, updated: str | None
          ) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """(ranges.json content, coverage table, method comparison) from a modeling table."""
    r = ranges(cross_validate(B0B2Blend, table, ERA, cfg.pipeline.eras))
    recent = cfg.pipeline.eras["s2"].first_test_year  # same split as baseline_check
    cov = coverage(r, recent)
    last = table.sort_values(["year", "quarter"]).iloc[-1]
    through = f"{int(last['year'])}Q{int(last['quarter'])}"
    return app_json(cov, through, updated), cov, compare_methods(r, recent,
                                                                 cfg.pipeline.random_seed)


def write_app_json(path: Path, data: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":"),
                               allow_nan=False), encoding="utf-8", newline="\n")
    return path


# --- report ----------------------------------------------------------------------------

def build_report(data: dict[str, Any], cov: pd.DataFrame, comp: pd.DataFrame) -> str:
    """Markdown report; every number comes from the arguments."""
    lines = [
        "# Yield range check", "",
        "Generated by `cropyield range-check` from the PSA CSVs only. PSA data through "
        f"{data['psa_data_through']}, last updated {data['psa_updated'] or 'not recorded'}.", "",
        f"{data['method']} The target is {TARGET:.0%}. For each test year only errors from "
        f"earlier years are used; the first {MIN_INTERVAL_YEARS} test years have no range.", ""]
    for crop in sorted(cov["crop"].unique(), reverse=True):
        lines += [f"## {CROP_NAMES.get(crop, crop)}: how often the shipped range held", "",
                  "| group | quarters tested | held | share | mean width t/ha |",
                  "|---|---|---|---|---|"]
        for r in cov[cov["crop"] == crop].itertuples():
            note = " (below target)" if r.scope == "area" and r.coverage < LOW_COVERAGE else ""
            lines.append(f"| {r.group}{note} | {r.tested} | {r.held} | {r.coverage:.0%} | "
                         f"{r.mean_width_t_ha:.2f} |")
        lines.append("")
    lines += [f"\"Below target\" marks areas under {LOW_COVERAGE:.0%}. With so few quarters per area, "
              "some of these gaps can be chance.", "",
              "## Would another method be better?", "",
              "The score adds the width of the range and a penalty for every miss; lower is "
              "better. The last column compares it with the shipped method, with a 95% "
              "interval from resampling test years (rough: six years per period).", "",
              "| crop | period | method | held | width t/ha | score | score vs shipped [95% CI] |",
              "|---|---|---|---|---|---|---|"]
    for r in comp.itertuples():
        diff = "" if r.method == "shipped" else (f"{r.score_vs_shipped:+.3f} "
                                                 f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}]")
        lines.append(f"| {r.crop} | {r.period} | {METHODS[r.method]} | {r.coverage:.0%} | "
                     f"{r.mean_width_t_ha:.2f} | {r.score:.3f} | {diff} |")
    lines += ["", "Lowest score per crop and period:", ""]
    for (crop, period), g in comp.groupby(["crop", "period"], sort=False):
        b = g.loc[g["score"].idxmin()]
        lines.append(f"- {crop}, {period}: {METHODS[b['method']]} ({b['score']:.3f})")
    lines += ["", "## Known limits", ""]
    for crop, c in sorted(data["crops"].items(), reverse=True):
        lines += [f"{CROP_NAMES.get(crop, crop)}:", "", *(f"- {t}" for t in c["limits"]), ""]
    lines += ["The method was reviewed with all test years visible. The clean test is the live "
              "log: ranges recorded before PSA publishes a quarter.", ""]
    return "\n".join(lines)


def run(cfg: Config, psa_dir: Path | None = None, out_dir: Path | None = None,
        app_data: Path | None = None) -> list[Path]:
    """Write `range_check.csv`, `range_check.md` and `ranges.json`; return their paths."""
    psa_dir = Path(psa_dir or cfg.pipeline.paths.raw / "psa")
    out_dir = Path(out_dir or cfg.pipeline.paths.reports)
    app_data = Path(app_data or cfg.pipeline.paths.reports.parent / "app" / "data")
    data, cov, comp = build(psa_table(psa_dir, cfg), cfg, psa_updated(psa_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    csv, md = out_dir / "range_check.csv", out_dir / "range_check.md"
    cov.assign(model=SHIPPED).to_csv(csv, index=False, float_format="%.6f", lineterminator="\n")
    md.write_text(build_report(data, cov, comp), encoding="utf-8", newline="\n")
    return [csv, md, write_app_json(app_data / "ranges.json", data)]


def main(argv: list[str] | None = None) -> None:
    """Measure how often the 80% yield ranges held PSA's figure; write the app's range data."""
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--config-dir", default=str(DEFAULT_CONFIG_DIR),
                    help="folder with pipeline.yaml and provinces.yaml (default: repo configs/)")
    ap.add_argument("--psa-dir", type=Path, help="folder with the PSA CSVs (default: data/raw/psa)")
    ap.add_argument("--out-dir", type=Path, help="report folder (default: reports/)")
    ap.add_argument("--app-data", type=Path, help="app data folder (default: app/data/)")
    a = ap.parse_args(argv)
    for path in run(load_config(a.config_dir), a.psa_dir, a.out_dir, a.app_data):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
