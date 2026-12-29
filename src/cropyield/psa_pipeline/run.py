"""Run the PSA pipeline: ingest -> validate -> transform -> store.

Usage:
    cropyield psa-pipeline                      # download, check and store
    cropyield psa-pipeline --accept-revisions   # PSA announced a large revision

Exit codes: 0 stored or nothing new, 1 data rejected (nothing stored), 2 PSA unreachable.
Every check of every run is appended to `<interim>/psa_checks.csv`.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from cropyield.config import DEFAULT_CONFIG_DIR, Config, load_config
from cropyield.psa_pipeline import ingest, store, transform, validate
from cropyield.psa_pipeline.validate import Check

STORED, NO_CHANGE, REJECTED, UNAVAILABLE = "stored", "no change", "rejected", "unavailable"
EXIT_CODES = {STORED: 0, NO_CHANGE: 0, REJECTED: 1, UNAVAILABLE: 2}


@dataclass
class Result:
    outcome: str
    message: str
    snapshot: ingest.Snapshot | None = None
    checks: list[Check] = field(default_factory=list)
    changed: list[Path] = field(default_factory=list)
    new_rows: int = 0


def history_path(cfg: Config) -> Path:
    return cfg.pipeline.paths.raw.parent / "store" / "psa_history.csv"


def log_path(cfg: Config) -> Path:
    return cfg.pipeline.paths.interim / "psa_checks.csv"


def _log(cfg: Config, now: datetime, r: Result) -> None:
    rows = [*r.checks, Check("run", r.outcome, r.message)]
    df = pd.DataFrame({"run_at_utc": now.isoformat(timespec="seconds"),
                       "snapshot": r.snapshot.id if r.snapshot else "",
                       "check": [c.name for c in rows], "status": [c.status for c in rows],
                       "detail": [c.detail for c in rows]})
    path = log_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def _process(cfg: Config, now: datetime, fetch: Callable[[], Mapping[str, bytes]],
             accept_revisions: bool) -> Result:
    # 1. ingest: keep the raw bytes first, so even a rejected download can be inspected
    try:
        raw = fetch()
    except ingest.SourceUnavailable as e:
        return Result(UNAVAILABLE, f"could not download from PSA: {e}")
    psa_dir = cfg.pipeline.paths.raw / "psa"
    try:
        snap = ingest.save_snapshot(raw, psa_dir / "snapshots", now)
    except ingest.RawDataChanged as e:
        return Result(REJECTED, str(e))

    # 2. validate
    try:
        parsed = transform.parse(raw)
    except Exception as e:  # any unreadable response is a failed check, not a crash
        c = Check("readable response", validate.FAIL, f"{type(e).__name__}: {e}")
        return Result(REJECTED, "nothing was stored", snap, [c])
    history = store.load_history(history_path(cfg))
    checks = validate.run_checks(parsed, store.latest_values(history), now.date(),
                                 accept_revisions)
    if validate.failed(checks):
        return Result(REJECTED, "nothing was stored; the previous data is still in use", snap,
                      checks)

    # 3. transform
    ground_truth = transform.to_ground_truth(parsed.tables, cfg)
    new = store.new_history_rows(validate.merged(parsed), history, snap.id, now)

    # 4. store
    changed = store.publish(parsed.tables, ground_truth, raw, history, new, snap,
                            psa_dir=psa_dir, interim=cfg.pipeline.paths.interim,
                            history_path=history_path(cfg))
    if not changed:
        return Result(NO_CHANGE, "same data as last time", snap, checks)
    return Result(STORED, f"{len(new)} new or revised figures", snap, checks, changed, len(new))


def run(cfg: Config, *, now: datetime | None = None,
        fetch: Callable[[], Mapping[str, bytes]] = ingest.fetch,
        accept_revisions: bool = False) -> Result:
    """Run all four steps and log every check. Nothing is stored unless all checks pass."""
    now = now or datetime.now(timezone.utc)
    result = _process(cfg, now, fetch, accept_revisions)
    _log(cfg, now, result)
    return result


def summary(r: Result) -> str:
    """Markdown summary (also shown on the GitHub Actions run page)."""
    lines = [f"## PSA data: {r.outcome}", "", f"{r.message[:1].upper()}{r.message[1:]}."]
    if r.snapshot:
        lines += ["", f"Snapshot `{r.snapshot.id}` ({'new' if r.snapshot.is_new else 'seen before'}"
                      f"), PSA table updated {r.snapshot.psa_updated or 'unknown'}."]
    if r.checks:
        cell = lambda s: s.replace("|", "/").replace("\n", " ")  # noqa: E731
        lines += ["", "| check | result | detail |", "|---|---|---|",
                  *(f"| {c.name} | {c.status} | {cell(c.detail)} |" for c in r.checks)]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    """Download PSA palay and corn data, check it, and store it only if every check passes."""
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--config-dir", default=str(DEFAULT_CONFIG_DIR),
                    help="folder with pipeline.yaml and provinces.yaml (default: repo configs/)")
    ap.add_argument("--accept-revisions", action="store_true",
                    help="allow PSA to have rewritten a large share of past values")
    ap.add_argument("--summary", type=Path, help="also append the summary to this file")
    args = ap.parse_args(argv)
    result = run(load_config(args.config_dir), accept_revisions=args.accept_revisions)
    text = summary(result)
    print(text)
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as f:
            f.write(text)
    if EXIT_CODES[result.outcome]:
        raise SystemExit(EXIT_CODES[result.outcome])


if __name__ == "__main__":
    main()
