"""Store: publish checked tables and keep a history of every value PSA has published.

- `<raw>/psa/palay_corn_*.csv` and `<interim>/ground_truth.parquet` are the current tables
  every other command reads. They are derived files, replaced as a whole.
- `data/store/psa_history.csv` is append-only and tracked in git: one row each time a
  province's quarterly palay or corn figure is new or changed. It makes PSA's revisions
  measurable: the first row of a quarter is what a live forecast could have known.
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from cropyield.psa_pipeline.ingest import Snapshot
from cropyield.psa_pipeline.transform import CSV_NAMES, KEYS
from cropyield.psa_pipeline.validate import CROP_PARTS, QUARTERS, REGION, VALUES

HISTORY_COLUMNS = [*KEYS, *VALUES, "snapshot", "loaded_at_utc"]


def replace_file(path: Path, content: bytes) -> bool:
    """Write `path` in one step; a crash never leaves half a file. False if unchanged."""
    path = Path(path)
    if path.exists() and path.read_bytes() == content:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(content)
    os.replace(tmp, path)
    return True


def load_history(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    df = pd.read_csv(path)
    if list(df.columns) != HISTORY_COLUMNS:
        raise ValueError(f"{path} has unexpected columns {list(df.columns)}")
    return df


def latest_values(history: pd.DataFrame) -> pd.DataFrame:
    """Newest stored figure per area, crop, year and quarter."""
    return history.drop_duplicates(KEYS, keep="last")[[*KEYS, *VALUES]].reset_index(drop=True)


def new_history_rows(df: pd.DataFrame, history: pd.DataFrame, snapshot: str,
                     loaded_at: datetime) -> pd.DataFrame:
    """Rows of `df` (merged table) that are new or differ from the newest stored figure."""
    d = df[(df["geolocation"] != REGION) & df["croptype"].isin(CROP_PARTS)
           & df["period"].isin(QUARTERS) & df[VALUES].notna().all(axis=1)]
    j = d.merge(latest_values(history).astype({"year": "int64"}), on=KEYS, how="left",
                suffixes=("", "_old"))
    same = np.ones(len(j), dtype=bool)
    for v in VALUES:
        same &= np.isclose(j[v], j[f"{v}_old"].astype(float), rtol=0, atol=0.005)
    new = j.loc[~same, [*KEYS, *VALUES]].sort_values(["year", "period", "croptype", "geolocation"])
    return new.assign(snapshot=snapshot,
                      loaded_at_utc=loaded_at.isoformat(timespec="seconds"))[HISTORY_COLUMNS]


def publish(tables: Mapping[str, pd.DataFrame], ground_truth: pd.DataFrame,
            raw: Mapping[str, bytes], history: pd.DataFrame, new_rows: pd.DataFrame,
            snapshot: Snapshot, *, psa_dir: Path, interim: Path, history_path: Path) -> list[Path]:
    """Write everything that changed; returns the changed paths. Safe to repeat."""
    files = {psa_dir / CSV_NAMES[n]: t.to_csv(index=False).encode() for n, t in tables.items()}
    files |= {psa_dir / f"_raw_{n}_response.json": c for n, c in raw.items()}
    files[interim / "ground_truth.parquet"] = ground_truth.to_parquet(index=False)
    if len(new_rows):
        old = history_path.read_bytes() if history_path.exists() else b""
        files[history_path] = old + new_rows.to_csv(index=False, header=not old,
                                                    lineterminator="\n").encode()
    return [p for p, content in files.items() if replace_file(p, content)]
