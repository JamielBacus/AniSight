"""Tests for cropyield.range_check with synthetic errors and PSA CSVs (no network)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cropyield import range_check as rc
from cropyield.config import load_config
from cropyield.ground_truth import AREA_CSV, PRODUCTION_CSV
from cropyield.models.select import earlier_fold_intervals

YEARS = range(2012, 2025)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def oof() -> pd.DataFrame:
    """Out-of-fold table: two crops, three areas; area C is three times as noisy."""
    rng = np.random.default_rng(1)
    rows = [(c, u, y, q, 1.0, 1.0 + rng.normal(0, s))
            for c in ("corn", "palay") for u, s in (("A", .1), ("B", .1), ("C", .3))
            for y in YEARS for q in (1, 2, 3, 4)]
    o = pd.DataFrame(rows, columns=["crop", "reporting_unit", "year", "quarter",
                                    "pred_log_yield", "log_yield"])
    return o.assign(yield_t_ha=np.exp(o["log_yield"]), pred_yield_t_ha=np.exp(1.0))


def test_conformal_quantile_uses_the_small_sample_correction():
    assert rc.conformal_quantile(np.arange(1, 10)) == 8     # ceil(10 * 0.8) = 8th of 9
    assert rc.conformal_quantile(np.array([1.0, 2.0])) == 2  # too few: the largest error


def test_shipped_ranges_are_the_ones_the_site_shows(oof):
    r = rc.ranges(oof)
    want = np.exp(earlier_fold_intervals(oof.assign(
        resid=oof["log_yield"] - oof["pred_log_yield"]))["pred_lo_log"].dropna())
    got = r[r["method"] == "shipped"]
    assert np.allclose(got["lo"], want)
    assert got["year"].min() == 2015  # three earlier test years are needed


def test_no_method_uses_the_test_year_or_later(oof):
    changed = oof.copy()
    late = changed["year"] >= 2020
    changed.loc[late, "log_yield"] += 5.0
    a, b = rc.ranges(oof), rc.ranges(changed)
    for m in rc.METHODS:
        x, y = a[a["method"] == m], b[b["method"] == m]
        upto = (x["year"] <= 2020).to_numpy()
        assert np.allclose(x.loc[upto, "width"], y.loc[upto, "width"]), m
        assert not np.allclose(x.loc[~upto, "width"], y.loc[~upto, "width"]), m


def test_area_methods_widen_the_noisy_area(oof):
    w = rc.ranges(oof).groupby(["method", "reporting_unit"])["width"].mean()
    for m in ("area_scaled", "area_own"):
        assert w[m, "C"] > 1.5 * w[m, "A"]
    assert w["shipped", "C"] == pytest.approx(w["shipped", "A"])


def test_score_adds_width_and_miss_penalty(oof):
    r = rc.ranges(oof)
    held = r["inside"]
    assert np.allclose(r.loc[held, "score"], r.loc[held, "width"])
    miss = r[~held]
    gap = np.maximum(miss["lo"] - miss["actual"], miss["actual"] - miss["hi"])
    assert np.allclose(miss["score"], miss["width"] + 10 * gap)


def test_coverage_counts_add_up(oof):
    r = rc.ranges(oof)
    cov = rc.coverage(r, 2021)
    n = (r["method"] == "shipped").sum() / 2
    for _, g in cov.groupby(["crop", "scope"]):
        assert g["tested"].sum() == n
    assert np.allclose(cov["coverage"], cov["held"] / cov["tested"])
    assert set(cov.loc[cov["scope"] == "period", "group"]) == {"2015-2020", "2021-2024"}


def test_app_json_marks_areas_below_target(oof):
    cov = rc.coverage(rc.ranges(oof), 2021)
    data = rc.app_json(cov, "2024Q4", None)
    for crop, c in data["crops"].items():
        assert c["areas"]["C"]["below_target"]
        assert not c["areas"]["A"]["below_target"]
        assert c["share"] == round(c["held"] / c["tested"], 4)
        assert any("typhoons" in t for t in c["limits"])


def test_run_writes_all_files_and_is_repeatable(tmp_path, cfg):
    rng = np.random.default_rng(0)
    t = pd.DataFrame([(g, c, y, f"Quarter {q}", 1000 * b * float(rng.uniform(.8, 1.2)), 1000.0)
                      for g in ("Davao Oriental", "Davao del Norte")
                      for c, b in (("Palay", 4.0), ("Corn", 1.5))
                      for y in range(2002, 2024) for q in (1, 2, 3, 4)],
                     columns=["geolocation", "croptype", "year", "period",
                              "production_mt", "area_ha"])
    t.drop(columns="area_ha").to_csv(tmp_path / PRODUCTION_CSV, index=False)
    t.drop(columns="production_mt").to_csv(tmp_path / AREA_CSV, index=False)
    first = [p.read_bytes() for p in rc.run(cfg, tmp_path, tmp_path / "r", tmp_path / "a")]
    again = [p.read_bytes() for p in rc.run(cfg, tmp_path, tmp_path / "r", tmp_path / "a")]
    assert first == again
    data = json.loads((tmp_path / "a" / "ranges.json").read_text(encoding="utf-8"))
    assert data["psa_data_through"] == "2023Q4" and data["psa_updated"] is None
    assert set(data["crops"]) == {"corn", "palay"}


def test_committed_site_data_agree(cfg):
    """ranges.json, forecast.json, findings.json and predictions.json tell one story."""
    folder = Path(cfg.pipeline.paths.reports).parent / "app" / "data"
    ranges, forecast, findings, preds = (
        json.loads((folder / f"{n}.json").read_text(encoding="utf-8"))
        for n in ("ranges", "forecast", "findings", "predictions"))
    assert ranges["psa_data_through"] == forecast["data_vintage"]
    for row in findings["interval_coverage"]:
        c = ranges["crops"][row["crop"]]
        assert c["tested"] == row["n_with_interval"]
        assert c["share"] == pytest.approx(row["coverage"], abs=1e-3)
        for area, a in c["areas"].items():
            rows = [x for x in preds[row["crop"]][area] if x["lo"] is not None]
            assert a["tested"] == len(rows)
            assert a["held"] == sum(x["lo"] <= x["actual"] <= x["hi"] for x in rows)
        assert set(forecast["forecasts"][row["crop"]]) <= set(c["areas"])
