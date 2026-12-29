"""Tests for cropyield.baseline_check with synthetic PSA CSVs (no network)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cropyield import baseline_check as bc
from cropyield.config import load_config
from cropyield.ground_truth import AREA_CSV, PRODUCTION_CSV

GEOS = ["Davao Oriental", "Davao del Norte"]


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def psa_dir(tmp_path_factory) -> Path:
    """Noisy yields for two provinces and both crops, 2002-2023 (synthetic)."""
    rng = np.random.default_rng(0)
    rows = [(g, crop, y, f"Quarter {q}", 1000.0 * base * float(rng.uniform(0.8, 1.2)), 1000.0)
            for g in GEOS for crop, base in (("Palay", 4.0), ("Corn", 1.5))
            for y in range(2002, 2024) for q in (1, 2, 3, 4)]
    t = pd.DataFrame(rows, columns=["geolocation", "croptype", "year", "period",
                                    "production_mt", "area_ha"])
    folder = tmp_path_factory.mktemp("psa")
    t.drop(columns="area_ha").to_csv(folder / PRODUCTION_CSV, index=False)
    t.drop(columns="production_mt").to_csv(folder / AREA_CSV, index=False)
    return folder


def _series(yields: dict[int, float]) -> pd.DataFrame:
    return pd.DataFrame({"reporting_unit": "A", "crop": "palay", "quarter": 1,
                         "year": list(yields), "log_yield": np.log(list(yields.values()))})


def _target(year: int) -> pd.DataFrame:
    return pd.DataFrame({"reporting_unit": ["A"], "crop": ["palay"], "quarter": [1],
                         "year": [year]})


def test_five_year_mean_uses_only_the_previous_five_years():
    train = _series({2009: 100.0, 2010: 1.0, 2011: 2.0, 2012: 3.0, 2013: 4.0, 2014: 5.0})
    m = bc.FiveYearMean().fit(train)
    assert np.exp(m.predict(_target(2015)))[0] == pytest.approx(3.0)
    assert not m.fallback_mask(_target(2015))[0]


def test_five_year_mean_needs_three_years_else_falls_back_to_b1():
    three = bc.FiveYearMean().fit(_series({2010: 1.0, 2012: 2.0, 2014: 6.0}))
    assert np.exp(three.predict(_target(2015)))[0] == pytest.approx(3.0)
    train = _series({2005: 4.0, 2013: 2.0, 2014: 2.0})
    two = bc.FiveYearMean().fit(train)
    assert two.fallback_mask(_target(2015))[0]
    assert two.predict(_target(2015))[0] == pytest.approx(train["log_yield"].mean())


@pytest.mark.parametrize("ci, expected", [((-0.2, -0.1), "AniSight better"),
                                          ((0.1, 0.2), "AniSight worse"),
                                          ((-0.1, 0.1), "no clear difference")])
def test_verdict(ci, expected):
    assert bc.verdict(*ci) == expected


def test_scramble_changes_only_the_given_years(psa_dir, tmp_path):
    out = bc.scramble(psa_dir, tmp_path / "s", from_year=2015, seed=1)
    for name, col in ((PRODUCTION_CSV, "production_mt"), (AREA_CSV, "area_ha")):
        a, b = pd.read_csv(psa_dir / name), pd.read_csv(out / name)
        early = a["year"] < 2015
        assert np.allclose(a.loc[early, col], b.loc[early, col])
        assert not np.isclose(a.loc[~early, col], b.loc[~early, col]).any()


def test_future_data_test_passes_and_control_moves(psa_dir, cfg):
    res = bc.future_data_test(psa_dir, cfg, [2012, 2020])
    assert (res["n"] == 2 * 16).all()
    assert (res["moved_future"] == 0).all()
    assert (res["moved_control"] > 0).all()


def test_future_data_test_catches_a_leak_in_cleaning(psa_dir, cfg, monkeypatch):
    clean = bc.psa_table

    def leaky(path, cfg):  # centres yields on a mean that includes later years
        t = clean(path, cfg)
        return t.assign(log_yield=t["log_yield"] - t["log_yield"].mean())

    monkeypatch.setattr(bc, "psa_table", leaky)
    assert (bc.future_data_test(psa_dir, cfg, [2015])["moved_future"] > 0).all()


def test_pick_as_you_go_uses_only_earlier_years():
    years = [2012, 2013, 2014, 2015, 2016]
    base = pd.DataFrame({"crop": "palay", "year": years, "yield_t_ha": 1.0})
    # B3 is best through 2014, then far worse; B0 is the reverse.
    oofs = {"B3": base.assign(pred_yield_t_ha=[1.1, 1.1, 1.1, 9.0, 1.0]),
            "B0": base.assign(pred_yield_t_ha=[1.5, 1.5, 1.5, 1.0, 1.2])}
    t, picks = bc.pick_as_you_go(oofs, "palay")
    assert picks == {2015: "B3", 2016: "B0"}  # 2015's own result is not used for 2015
    t = t.set_index("model")
    assert t.loc["picked", "mae"] == pytest.approx((8.0 + 0.2) / 2)
    assert (t["n"] == 2).all()


def test_new_unit_rows_counts_regrouped_areas():
    table = pd.DataFrame({"reporting_unit": ["A", "A", "B"], "crop": "palay",
                          "year": [2020, 2020, 2020], "quarter": [1, 2, 2]})
    assert bc.new_unit_rows(table, table.iloc[1:]) == 1  # B is new in Q2


def test_run_writes_the_same_report_twice(psa_dir, cfg, tmp_path):
    csv, md, ok = bc.run(cfg, psa_dir, tmp_path / "a")
    csv2, md2, _ = bc.run(cfg, psa_dir, tmp_path / "b")
    assert ok
    assert csv.read_bytes() == csv2.read_bytes() and md.read_bytes() == md2.read_bytes()
    t = pd.read_csv(csv)
    assert set(t["model"]) == set(bc.MODELS)
    assert set(t["period"]) == {"2012-2023", "2012-2020", "2021-2023"}
    # every model is scored on the same rows
    assert (t.groupby(["crop", "rows", "period"])["n"].nunique() == 1).all()
    assert "nan" not in md.read_text(encoding="utf-8").lower()
