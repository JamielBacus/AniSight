"""Validate: check PSA's numbers before anything downstream can read them.

Every check returns pass, warn or fail. One fail blocks the whole download: a partly good
table is harder to reason about than last quarter's complete one, which stays in place.

Limits were set from the real table (1987-2026 Q3), not guessed:
- Totals: quarters add up to the year, crop types to the crop and provinces to the region
  within 0.01 everywhere, so a gap above TOTAL_TOLERANCE means a damaged table.
- Yield: observed 0.30 to 6.08 t/ha over every area and crop type; allowed 0.2 to 10.
- Regional yield vs its own 5-year median: observed ratio 0.87 to 1.21 for palay and 0.55
  to 1.74 for corn; allowed 0.7 to 1.4 and 0.45 to 2. This catches unit changes that stay
  inside the yield limits, such as acres for hectares (ratio 0.40).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from cropyield.download_psa import CROPS, GEOS, PERIODS
from cropyield.psa_pipeline.transform import KEYS, Parsed

PASS, WARN, FAIL, SKIP = "pass", "warn", "fail", "skipped"

UNITS = {"production": "metric tons", "area": "hectares"}  # must appear in PSA's title
REGION = "REGION XI (DAVAO REGION)"
ANNUAL = "Annual"
QUARTERS = [p for p in PERIODS if p != ANNUAL]
CROP_PARTS = {"Palay": ["Irrigated Palay", "Rainfed Palay"],
              "Corn": ["White Corn", "Yellow Corn"]}
VALUES = ["production_mt", "area_ha"]

TOTAL_TOLERANCE = 1.0            # t or ha
YIELD_LIMITS = (0.2, 10.0)       # t/ha
# latest quarter / median of the previous 5 years
REGION_YIELD_RATIO = {"Palay": (0.7, 1.4), "Corn": (0.45, 2.0)}
STALE_AFTER_DAYS = 75            # Q3 2026 was out 29 days after the quarter ended
MAX_REVISED_SHARE = 0.10         # PSA revises recent quarters; 10% is about four years


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str


def _result(name: str, bad: list[str], ok: str, status: str = FAIL) -> Check:
    if not bad:
        return Check(name, PASS, ok)
    more = f" (+{len(bad) - 3} more)" if len(bad) > 3 else ""
    return Check(name, status, "; ".join(bad[:3]) + more)


def _names(rows: pd.DataFrame) -> list[str]:
    return [f"{r.geolocation}, {r.croptype}, {r.year} {r.period}"
            for r in rows.itertuples(index=False)]


def quarter_index(year: int, period: str) -> int:
    return year * 4 + int(period[-1]) - 1


def quarter_name(index: int) -> str:
    return f"{index // 4} Q{index % 4 + 1}"


def merged(parsed: Parsed) -> pd.DataFrame:
    """Production and area side by side; needs unique keys."""
    return parsed.tables["production"].merge(parsed.tables["area"], on=KEYS, how="outer",
                                             validate="one_to_one")


def latest_quarter(df: pd.DataFrame) -> int | None:
    """Index of the newest quarter with any published value."""
    q = df[df["period"].isin(QUARTERS) & df[VALUES].notna().any(axis=1)]
    return max((quarter_index(y, p) for y, p in zip(q["year"], q["period"])), default=None)


# --- structure ----------------------------------------------------------------------

def check_units(parsed: Parsed) -> Check:
    bad = [f"{n} title does not say '{u}': {parsed.labels[n]!r}" for n, u in UNITS.items()
           if u not in parsed.labels[n].lower()]
    return _result("units in title", bad, "metric tons and hectares")


def check_duplicates(parsed: Parsed) -> Check:
    bad = [f"{n}: {k}" for n, t in parsed.tables.items()
           for k in _names(t[t.duplicated(KEYS)])]
    return _result("duplicates", bad, "every row is unique")


def check_complete(parsed: Parsed) -> Check:
    """Same areas, crops, periods and an unbroken run of years in both tables."""
    bad, seen = [], []
    for n, t in parsed.tables.items():
        if t.empty:
            bad.append(f"{n}: no rows")
            continue
        years = range(int(t["year"].min()), int(t["year"].max()) + 1)
        want = pd.MultiIndex.from_product([GEOS, CROPS, years, PERIODS], names=KEYS)
        have = pd.MultiIndex.from_frame(t[KEYS])
        missing, extra = want.difference(have), have.difference(want)
        bad += [f"{n}: {len(missing)} rows absent, e.g. {missing[0]}"] if len(missing) else []
        bad += [f"{n}: {len(extra)} unexpected rows, e.g. {extra[0]}"] if len(extra) else []
        seen.append((years[0], years[-1]))
    if len(set(seen)) > 1:
        bad.append(f"production and area cover different years: {seen}")
    return _result("complete table", bad, f"{len(GEOS)} areas, {len(CROPS)} crop types, "
                                          f"{seen[0][0]}-{seen[0][1]}" if seen else "")


# --- values -------------------------------------------------------------------------

def check_missing(df: pd.DataFrame) -> Check:
    """No blanks up to the newest published quarter (later quarters are not out yet)."""
    last = latest_quarter(df)
    if last is None:
        return Check("missing values", FAIL, "no published values at all")
    due = [y < (last + 1) // 4 if p == ANNUAL else quarter_index(y, p) <= last
           for y, p in zip(df["year"], df["period"])]
    blank = df[df[VALUES].isna().any(axis=1) & np.array(due)]
    return _result("missing values", _names(blank), f"none up to {quarter_name(last)}")


def check_impossible(df: pd.DataFrame) -> Check:
    v = df[VALUES]
    y = df["production_mt"] / df["area_ha"].where(df["area_ha"] > 0)
    lo, hi = YIELD_LIMITS
    rules = {"negative or infinite": ((v < 0) | np.isinf(v)).any(axis=1),
             "production without area": (df["area_ha"] == 0) & (df["production_mt"] > 0),
             f"yield outside {lo}-{hi} t/ha": (y < lo) | (y > hi)}
    bad = [f"{why}: {k}" for why, mask in rules.items() for k in _names(df[mask])]
    return _result("impossible values", bad, f"yields {y.min():.2f}-{y.max():.2f} t/ha")


def check_totals(df: pd.DataFrame) -> Check:
    """Quarters = year, crop types = crop, provinces = region."""
    q = df[df["period"].isin(QUARTERS)]
    pairs = [("quarters vs annual", q, df[df["period"] == ANNUAL],
              ["geolocation", "croptype", "year"], len(QUARTERS)),
             ("provinces vs region", q[q["geolocation"] != REGION], q[q["geolocation"] == REGION],
              ["croptype", "year", "period"], len(GEOS) - 1)]
    pairs += [(f"types vs {crop}", q[q["croptype"].isin(parts)], q[q["croptype"] == crop],
               ["geolocation", "year", "period"], len(parts))
              for crop, parts in CROP_PARTS.items()]
    bad, worst = [], 0.0
    for name, parts, total, by, n in pairs:
        gap = (parts.groupby(by)[VALUES].sum(min_count=n) - total.set_index(by)[VALUES]).abs()
        worst = max(worst, float(np.nan_to_num(gap.max().max())))
        for key, r in gap[(gap > TOTAL_TOLERANCE).any(axis=1)].iterrows():
            bad.append(f"{name}: {' '.join(map(str, key))} off by {r.max():,.0f}")
    return _result("totals add up", bad, f"largest gap {worst:.2f}")


def region_yield_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """Regional yield of each crop-quarter over its median in the previous 5 years."""
    d = df[(df["geolocation"] == REGION) & df["croptype"].isin(CROP_PARTS)
           & df["period"].isin(QUARTERS)].sort_values("year")
    d = d.assign(yield_t_ha=d["production_mt"] / d["area_ha"].where(d["area_ha"] > 0))
    d["ratio"] = d["yield_t_ha"] / d.groupby(["croptype", "period"])["yield_t_ha"].transform(
        lambda s: s.shift().rolling(5, min_periods=3).median())
    return d


def check_yield_level(df: pd.DataFrame) -> Check:
    """Newest regional yield against its own recent past (unit changes, wrong table)."""
    last = latest_quarter(df)
    d = region_yield_ratio(df)
    d = d[[quarter_index(y, p) == last for y, p in zip(d["year"], d["period"])]]
    text = [f"{r.croptype} {r.ratio:.2f}x" for r in d.itertuples()]
    bad = []
    for t, crop, r in zip(text, d["croptype"], d["ratio"]):
        lo, hi = REGION_YIELD_RATIO[crop]
        if not lo <= r <= hi:
            bad.append(f"{t} its 5-year median (allowed {lo}-{hi}): check the units")
    return _result("yield level", bad, ", ".join(text) + " the 5-year median")


# --- time ---------------------------------------------------------------------------

def expected_quarter(today: date, after_days: int = STALE_AFTER_DAYS) -> int:
    """Newest quarter that ended at least `after_days` before `today`."""
    d = today - timedelta(days=after_days - 1)  # first day after the newest such quarter
    return d.year * 4 + (d.month - 1) // 3 - 1


def check_fresh(df: pd.DataFrame, today: date) -> Check:
    last, want = latest_quarter(df), expected_quarter(today)
    if last is None or last < want:
        have = "nothing" if last is None else quarter_name(last)
        return Check("fresh data", FAIL, f"PSA has {have} but {quarter_name(want)} ended at "
                                         f"least {STALE_AFTER_DAYS} days ago")
    return Check("fresh data", PASS, f"newest quarter {quarter_name(last)}")


def check_history(df: pd.DataFrame, stored: pd.DataFrame, accept_revisions: bool) -> Check:
    """Compare with the values stored last time: nothing lost, few values rewritten."""
    if stored.empty:
        return Check("change vs last run", PASS, "first run, nothing to compare with")
    j = stored.merge(df, on=KEYS, how="left", suffixes=("_old", ""))
    lost = j[j[VALUES].isna().any(axis=1)]
    if len(lost):
        return _result("change vs last run", [f"no longer published: {k}" for k in _names(lost)],
                       "")
    changed = np.zeros(len(j), dtype=bool)
    for v in VALUES:
        changed |= ~np.isclose(j[v], j[f"{v}_old"], rtol=0, atol=0.005)
    n, share = int(changed.sum()), float(changed.mean())
    if share > MAX_REVISED_SHARE and not accept_revisions:
        return Check("change vs last run", FAIL,
                     f"{n} of {len(j)} stored values changed ({share:.0%}); if PSA announced a "
                     "revision, run again with --accept-revisions")
    if n:
        return _result("change vs last run", [f"{n} of {len(j)} values revised by PSA",
                                              *_names(j[changed])], "", WARN)
    return Check("change vs last run", PASS, f"all {len(j)} stored values unchanged")


def run_checks(parsed: Parsed, stored: pd.DataFrame, today: date,
               accept_revisions: bool = False) -> list[Check]:
    """All checks in order. Value checks need a sound table, so they are skipped without one.

    `stored`: latest stored values (KEYS + VALUES), see `store.latest_values`.
    """
    checks = [check_units(parsed), check_duplicates(parsed), check_complete(parsed)]
    if any(c.status == FAIL for c in checks[1:]):
        return [*checks, Check("value checks", SKIP, "the table structure is wrong")]
    df = merged(parsed)
    checks.append(check_missing(df))
    if latest_quarter(df) is None:
        return [*checks, Check("value checks", SKIP, "no published values")]
    return [*checks, check_impossible(df), check_totals(df), check_yield_level(df),
            check_fresh(df, today), check_history(df, stored, accept_revisions)]


def failed(checks: list[Check]) -> bool:
    return any(c.status == FAIL for c in checks)
