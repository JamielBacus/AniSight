"""Every result in README.md must match a file written by this repo's code.

If this fails after a data update, the reports changed: update the README text.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
README = (ROOT / "README.md").read_text(encoding="utf-8")
PROSE = " ".join(re.sub(r"```.*?```", " ", README, flags=re.S).split())
CROPS = ("palay", "corn")
MODELS = {"**AniSight**": "B3", "Same quarter last year": "B0",
          "Average of previous 5 years": "AVG5", "Average of all earlier years": "B1"}


def _baselines() -> pd.DataFrame:
    return pd.read_csv(REPORTS / "baseline_check.csv").set_index(
        ["rows", "crop", "period", "model"])


def _table_lines() -> list[str]:
    """The comparison table as the reports say it should read (best value in bold)."""
    b = _baselines().loc["same_5y"]
    periods = b.index.get_level_values("period").unique()
    cols = [(c, p) for c in CROPS for p in (periods[0], periods[-1])]
    assert "2012-2026" in {p for _, p in cols} and "2021-2026" in {p for _, p in cols}
    best = {c: min(b.loc[(*c, m), "mae"] for m in MODELS.values()) for c in cols}
    lines = []
    for label, m in MODELS.items():
        cells = []
        for c in cols:
            v = b.loc[(*c, m), "mae"]
            cells.append(f"**{v:.3f}**" if v == best[c] else f"{v:.3f}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    n = [str(int(b.loc[(*c, "B3"), "n"])) for c in cols]
    return [*lines, "| Quarters tested | " + " | ".join(n) + " |"]


def _claims() -> list[str]:
    """Each sentence part with a result, built from the files that hold it."""
    every = _baselines().loc["all"]
    r = pd.read_csv(REPORTS / "range_check.csv").set_index(
        ["crop", "scope", "group"]).sort_index()
    findings = json.loads((ROOT / "app/data/findings.json").read_text(encoding="utf-8"))
    sat = findings["headline"]
    prod = {x["crop"]: x["coverage"] for x in findings["production_range_coverage"]["rows"]}
    check = (REPORTS / "baseline_check.md").read_text(encoding="utf-8")
    n_pred, moved = re.search(r"\| AniSight \(B3\) \| (\d+) \| (\d+) \| \d+ \|", check).groups()
    hist = pd.read_csv(ROOT / "data/store/psa_history.csv")
    last = hist.sort_values(["year", "period"]).iloc[-1]
    fc = pd.read_csv(REPORTS / "forecasts.csv")
    fc = fc[~fc["backfill"].astype(bool)]
    made = pd.to_datetime(fc["made_at_utc"]).iloc[-1]
    quarter = fc["target_quarter"].iloc[-1]
    fc = fc[fc["target_quarter"] == quarter]

    def held(crop, scope, group):
        x = r.loc[(crop, scope, group)]
        return int(x["held"]), int(x["tested"]), f"{x['coverage']:.0%}"

    def worst(crop):
        years = r.loc[(crop, "year")].sort_values("coverage")
        x = years.iloc[0]
        return int(x["held"]), int(x["tested"]), years.index[0]

    (ph, pn, ps), (ch, cn, cs) = (held(c, "all", "2015-2026") for c in CROPS)
    (pwh, pwn, pwy), (cwh, cwn, cwy) = worst("palay"), worst("corn")
    err = {c: every.loc[(c, "2012-2026", "B3")] for c in CROPS}
    assert sat["n_better_than_b2"] == 0
    return [
        f"{hist['year'].min()} to Q{last['period'][-1]} {last['year']}",
        f"None of the {sat['n_satellite_runs']} model runs",
        f"and {sat['n_worse_than_b2']} were clearly worse",
        f"{moved} of {n_pred} predictions changed",
        f"on all {int(err['palay']['n'])} test quarters per crop: {err['palay']['mape']:.1f}% "
        f"for palay and {err['corn']['mape']:.1f}% for corn",
        f"{ps} of palay quarters ({ph} of {pn}) and {cs} of corn quarters ({ch} of {cn})",
        f"held {pwh} of {pwn} palay quarters ({pwy}) and {cwh} of {cwn} corn quarters ({cwy})",
        f"held {held('palay', 'area', 'Davao Occidental')[2]} of the time in Davao Occidental "
        f"and {held('palay', 'area', 'Davao del Sur')[2]} in Davao del Sur",
        f"held only {prod['palay']:.0%} of the time for palay and {prod['corn']:.0%} for corn",
        f"{len(fc)} forecasts for Q{quarter[-1]} {quarter[:4]}, logged on "
        f"{made.day} {made:%B %Y}",
    ]


def test_comparison_table_matches_the_report():
    for line in _table_lines():
        assert line in README.splitlines(), line


def test_every_result_matches_a_report():
    for claim in _claims():
        assert claim in PROSE, claim


def test_no_other_result_is_quoted():
    """After removing the checked claims, no percentage, decimal or "x of y" is left."""
    rest = "\n".join(x for x in README.splitlines() if x not in _table_lines())
    rest = " ".join(re.sub(r"```.*?```", " ", rest, flags=re.S).split())
    for claim in _claims():
        rest = rest.replace(claim, " ")
    rest = rest.replace("80% range", " ").replace("Python 3.11", " ")
    rest = rest.replace("at least 3 of the previous 5 years", " ")
    assert re.findall(r"\d+(?:\.\d+)?%|\d+\.\d+|\d+ of \d+", rest) == []


@pytest.mark.parametrize("model, crop, period, verdict", [
    ("B0", "palay", "2012-2026", "AniSight better"),
    ("B0", "corn", "2012-2026", "no clear difference"),
    ("B0", "palay", "2021-2026", "no clear difference"),
    ("B0", "corn", "2021-2026", "no clear difference"),
    *[("AVG5", c, "2012-2026", "no clear difference") for c in CROPS],
    *[("AVG5", c, "2021-2026", "AniSight better") for c in CROPS],
    *[("B1", c, p, "AniSight better") for c in CROPS for p in ("2012-2026", "2021-2026")],
])
def test_baseline_wording_matches_the_verdicts(model, crop, period, verdict):
    assert _baselines().loc[("same_5y", crop, period, model), "verdict"] == verdict


def test_links_point_to_real_files():
    for doc in (ROOT / "README.md", ROOT / "docs/RUNBOOK.md"):
        text = doc.read_text(encoding="utf-8")
        for target in re.findall(r"\]\((?!https?:)([^)#]+)(?:#[^)]*)?\)", text):
            assert (doc.parent / target).exists(), f"{doc.name}: {target}"
