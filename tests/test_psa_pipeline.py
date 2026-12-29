"""Tests for the PSA pipeline with synthetic PSA responses (no network).

`response()` builds the same JSON PSA sends. Each bad-data test damages one thing and
checks that the right check fails and that the stored data does not change.
"""
from __future__ import annotations

import dataclasses
import json
from datetime import datetime, timezone

import pandas as pd
import pytest

from cropyield import download_psa
from cropyield.config import load_config
from cropyield.psa_pipeline import ingest, run as pipeline, store, transform, validate

NOW = datetime(2026, 12, 29, tzinfo=timezone.utc)
YEARS = range(2014, 2027)
PROVINCES = [g for g in download_psa.GEOS if g != validate.REGION]
PART_YIELD = {"Irrigated Palay": 4.4, "Rainfed Palay": 2.9, "White Corn": 1.1, "Yellow Corn": 2.4}
VALUES = validate.VALUES
UPDATED = "2026-10-29T01:00:00Z"
TITLES = {"production": "Palay and Corn: Volume of Production in Metric Tons",
          "area": "Palay and Corn: Area Harvested in Hectares"}


def parts(last=(2026, 3)) -> pd.DataFrame:
    """Province x crop type x quarter figures up to `last`; totals are added later."""
    rows = []
    for g, geo in enumerate(PROVINCES):
        for crop, base in PART_YIELD.items():
            for y in YEARS:
                for q in (1, 2, 3, 4):
                    if (y, q) <= last:
                        area = 1000.0 + 100 * g + 10 * q
                        yld = base * (1 + 0.01 * ((y * 3 + q + g) % 7))
                        rows.append((geo, crop, y, f"Quarter {q}", round(area * yld, 2), area))
    return pd.DataFrame(rows, columns=[*transform.KEYS, *VALUES])


def with_totals(p: pd.DataFrame) -> pd.DataFrame:
    """Add the crop, region and annual totals PSA publishes, then blank future cells."""
    crop_of = {part: crop for crop, ps in validate.CROP_PARTS.items() for part in ps}
    d = pd.concat([p, p.assign(croptype=p["croptype"].map(crop_of))])
    d = pd.concat([d, d.assign(geolocation=validate.REGION)])
    d = d.groupby(transform.KEYS)[VALUES].sum()
    year = d.groupby(["geolocation", "croptype", "year"])[VALUES].agg(["sum", "count"])
    full = year[(VALUES[0], "count")] == 4
    annual = pd.DataFrame({v: year[(v, "sum")][full] for v in VALUES}).reset_index()
    annual = annual.assign(period="Annual").set_index(transform.KEYS)
    grid = pd.MultiIndex.from_product(
        [download_psa.GEOS, download_psa.CROPS, YEARS, download_psa.PERIODS], names=transform.KEYS)
    return pd.concat([d, annual]).reindex(grid).round(2).reset_index()


def response(table: pd.DataFrame, titles=TITLES, updated=UPDATED) -> dict[str, bytes]:
    """`table` (a full grid) as PSA's two JSON-stat responses."""
    raw = {}
    for name, value in (("production", "production_mt"), ("area", "area_ha")):
        t = table.sort_values(transform.KEYS, kind="stable")
        labels = [list(dict.fromkeys(t[k])) for k in transform.KEYS]
        ids = ["Geolocation", "Ecosystem/Croptype", "Year", "Period"]
        dims = {i: {"category": {"index": {str(n): n for n in range(len(ls))},
                                 "label": {str(n): str(x) for n, x in enumerate(ls)}}}
                for i, ls in zip(ids, labels)}
        ds = {"dimension": {**dims, "id": ids, "size": [len(ls) for ls in labels]},
              "label": titles[name], "updated": updated,
              "value": [None if pd.isna(v) else float(v) for v in t[value]]}
        raw[name] = json.dumps({"dataset": ds}).encode()
    return raw


@pytest.fixture
def cfg(tmp_path):
    base = load_config()
    paths = dataclasses.replace(base.pipeline.paths, raw=tmp_path / "data" / "raw",
                                interim=tmp_path / "data" / "interim")
    return dataclasses.replace(base, pipeline=dataclasses.replace(base.pipeline, paths=paths))


def go(cfg, raw, now=NOW, **kw) -> pipeline.Result:
    return pipeline.run(cfg, now=now, fetch=lambda: raw, **kw)


def stored_files(cfg) -> dict[str, bytes]:
    """Everything other commands read, plus the history (not raw snapshots or the log)."""
    root = cfg.pipeline.paths.raw.parent
    skip = ("snapshots", "psa_checks.csv")
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*"))
            if p.is_file() and not any(s in p.parts for s in skip)}


def failing(r: pipeline.Result) -> list[str]:
    return [c.name for c in r.checks if c.status == validate.FAIL]


@pytest.fixture(scope="module")
def good() -> pd.DataFrame:
    return with_totals(parts())


# --- normal runs --------------------------------------------------------------------

def test_first_run_stores_checked_tables(cfg, good):
    r = go(cfg, response(good))
    assert (r.outcome, failing(r)) == (pipeline.STORED, [])
    gt = pd.read_parquet(cfg.pipeline.paths.interim / "ground_truth.parquet")
    row = gt[(gt.province == "Davao Oriental") & (gt.crop == "corn") & (gt.year == 2026)
             & (gt.quarter == 3)].iloc[0]
    want = good[(good.geolocation == "Davao Oriental") & (good.croptype == "Corn")
                & (good.year == 2026) & (good.period == "Quarter 3")].iloc[0]
    assert row.production_mt == want.production_mt and row.area_ha == want.area_ha
    history = store.load_history(pipeline.history_path(cfg))
    assert len(history) == r.new_rows == len(PROVINCES) * 2 * (12 * 4 + 3)
    assert not history.duplicated(transform.KEYS).any()


def test_rerun_changes_nothing(cfg, good):
    go(cfg, response(good))
    before = stored_files(cfg)
    r = go(cfg, response(good), now=NOW.replace(hour=5))
    assert r.outcome == pipeline.NO_CHANGE and not r.snapshot.is_new
    assert stored_files(cfg) == before
    assert len(list((cfg.pipeline.paths.raw / "psa" / "snapshots").iterdir())) == 1


def test_run_repairs_a_missing_current_file(cfg, good):
    go(cfg, response(good))
    before = stored_files(cfg)
    (cfg.pipeline.paths.raw / "psa" / "palay_corn_area.csv").unlink()
    go(cfg, response(good))
    assert stored_files(cfg) == before


def test_new_quarter_adds_only_its_rows(cfg, good):
    go(cfg, response(with_totals(parts(last=(2026, 2)))), now=datetime(2026, 9, 1, tzinfo=timezone.utc))
    old = pipeline.history_path(cfg).read_bytes()
    r = go(cfg, response(good))
    assert r.outcome == pipeline.STORED and r.new_rows == len(PROVINCES) * 2
    assert pipeline.history_path(cfg).read_bytes().startswith(old)  # append-only
    assert len(list((cfg.pipeline.paths.raw / "psa" / "snapshots").iterdir())) == 2


def test_small_revision_is_stored_and_keeps_the_first_figure(cfg, good):
    go(cfg, response(good))
    p = parts()
    hit = (p.geolocation == "Davao Oriental") & (p.croptype == "White Corn") & (p.year == 2026) \
        & (p.period == "Quarter 3")
    p.loc[hit, "production_mt"] += 50
    r = go(cfg, response(with_totals(p)))
    assert r.outcome == pipeline.STORED and r.new_rows == 1
    assert [c.name for c in r.checks if c.status == validate.WARN] == ["change vs last run"]
    h = store.load_history(pipeline.history_path(cfg))
    h = h[(h.geolocation == "Davao Oriental") & (h.croptype == "Corn") & (h.year == 2026)
          & (h.period == "Quarter 3")]
    assert len(h) == 2 and h.production_mt.diff().iloc[1] == pytest.approx(50)
    assert store.latest_values(h).production_mt.iloc[0] == h.production_mt.iloc[1]


def test_csvs_match_the_plain_downloader(cfg, good, tmp_path, monkeypatch):
    raw = response(good)
    go(cfg, raw)
    monkeypatch.setattr(download_psa, "fetch_table", lambda s, name: (raw[name], None))
    monkeypatch.setattr(download_psa, "check_cube", lambda ds, query: None)
    for name, path in download_psa.download(tmp_path / "plain").items():
        assert pd.read_csv(path).equals(pd.read_csv(cfg.pipeline.paths.raw / "psa" / path.name))


# --- bad data -----------------------------------------------------------------------

def _edit(change):
    """Damage province figures before totals are computed, so totals still add up."""
    def make():
        p = parts()
        change(p)
        return response(with_totals(p))
    return make


def _cell(change):
    """Damage the finished table."""
    def make():
        t = with_totals(parts())
        t = change(t)
        return response(t)
    return make


def _newest(p):
    return (p["year"] == 2026) & (p["period"] == "Quarter 3")


def _set(col, value, where):
    def change(t):
        t.loc[where(t), col] = value
        return t
    return change


def _scale(cols, factor, where=lambda p: p["year"] > 0):
    def change(p):
        p.loc[where(p), cols] *= factor
    return change


def _one(t):
    return ((t["geolocation"] == "Davao Oriental") & (t["croptype"] == "Corn")
            & (t["year"] == 2020) & (t["period"] == "Quarter 1"))


def _truncated():
    raw = response(with_totals(parts()))
    return {**raw, "area": raw["area"][:500]}


def _repeated_year():
    raw = response(with_totals(parts()))
    return {n: c.replace(b'"2019"', b'"2020"') for n, c in raw.items()}


BAD = {
    "blank value": (_cell(_set("production_mt", None, _one)), "missing values"),
    "negative value": (_cell(_set("area_ha", -5.0, _one)), "impossible values"),
    "production without area": (_cell(_set("area_ha", 0.0, _one)), "impossible values"),
    "one wrong figure": (_cell(_set("production_mt", 2500.0, _one)), "totals add up"),
    "kilograms, not tons": (_edit(_scale("production_mt", 1000)), "impossible values"),
    "acres in the newest quarter": (_edit(_scale("area_ha", 2.471, _newest)), "yield level"),
    "acres everywhere": (_edit(_scale("area_ha", 2.471)), "change vs last run"),
    "unit in the title": (lambda: response(with_totals(parts()), titles={
        **TITLES, "area": "Palay and Corn: Area Harvested in Acres"}), "units in title"),
    "repeated year": (_repeated_year, "duplicates"),
    "area dropped": (_cell(lambda t: t[t["geolocation"] != "Davao Oriental"]), "complete table"),
    "older table": (lambda: response(with_totals(parts(last=(2026, 2)))), "change vs last run"),
    "cut-off file": (_truncated, "readable response"),
}


@pytest.mark.parametrize("case", BAD)
def test_bad_data_is_rejected_logged_and_not_stored(cfg, good, case):
    go(cfg, response(good))
    before = stored_files(cfg)
    make, check = BAD[case]
    r = go(cfg, make())
    assert r.outcome == pipeline.REJECTED
    assert check in failing(r)
    assert stored_files(cfg) == before
    log = pd.read_csv(pipeline.log_path(cfg))
    last = log[log["snapshot"] == r.snapshot.id]
    assert set(last.loc[last["status"] == "fail", "check"]) == set(failing(r))
    assert last.iloc[-1]["status"] == pipeline.REJECTED


def test_stale_data_fails(cfg, good):
    r = go(cfg, response(good), now=datetime(2027, 4, 1, tzinfo=timezone.utc))
    assert r.outcome == pipeline.REJECTED and failing(r) == ["fresh data"]
    assert stored_files(cfg) == {}


@pytest.mark.parametrize("day, quarter", [("2026-12-13", "2026 Q2"), ("2026-12-14", "2026 Q3"),
                                          ("2027-03-15", "2026 Q3"), ("2027-03-16", "2026 Q4")])
def test_expected_quarter(day, quarter):
    d = datetime.fromisoformat(day).date()
    assert validate.quarter_name(validate.expected_quarter(d)) == quarter


def test_large_revision_needs_a_flag(cfg, good):
    go(cfg, response(good))
    raw = _edit(_scale("production_mt", 1.05, lambda p: p["year"] >= 2020))()
    assert go(cfg, raw).outcome == pipeline.REJECTED
    r = go(cfg, raw, accept_revisions=True)
    assert r.outcome == pipeline.STORED and r.new_rows == len(PROVINCES) * 2 * (6 * 4 + 3)


def test_psa_unreachable_is_not_a_data_failure(cfg):
    def down():
        raise ingest.SourceUnavailable("403")
    r = pipeline.run(cfg, now=NOW, fetch=down)
    assert r.outcome == pipeline.UNAVAILABLE and stored_files(cfg) == {}
    assert "unavailable" in set(pd.read_csv(pipeline.log_path(cfg))["status"])


def test_edited_raw_file_is_caught(cfg, good):
    r = go(cfg, response(good))
    f = r.snapshot.path / "area.json"
    f.write_bytes(f.read_bytes() + b" ")
    again = go(cfg, response(good))
    assert again.outcome == pipeline.REJECTED and "edited" in again.message


@pytest.mark.parametrize("outcome, code", [(pipeline.REJECTED, 1), (pipeline.UNAVAILABLE, 2)])
def test_main_exit_code_and_summary(monkeypatch, tmp_path, outcome, code):
    result = pipeline.Result(outcome, "why", checks=[validate.Check("a", "fail", "x | y")])
    monkeypatch.setattr(pipeline, "run", lambda cfg, accept_revisions: result)
    with pytest.raises(SystemExit) as e:
        pipeline.main(["--summary", str(tmp_path / "s.md")])
    assert e.value.code == code
    assert "| a | fail | x / y |" in (tmp_path / "s.md").read_text(encoding="utf-8")
