"""Transform: raw PSA responses -> tidy tables -> ground-truth table. No checks here."""
from __future__ import annotations

import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from cropyield.config import Config
from cropyield.download_psa import TABLES, jsonstat2_to_frame, read_response, tidy
from cropyield.ground_truth import AREA_CSV, PRODUCTION_CSV, load_psa

KEYS = ["geolocation", "croptype", "year", "period"]
CSV_NAMES = {"production": PRODUCTION_CSV, "area": AREA_CSV}


@dataclass(frozen=True)
class Parsed:
    tables: dict[str, pd.DataFrame]  # "production" / "area" -> tidy rows
    labels: dict[str, str]           # PSA's table titles, which state the units


def parse(raw: Mapping[str, bytes]) -> Parsed:
    """Raw responses as tidy tables (KEYS + value), values exactly as PSA sent them."""
    tables, labels = {}, {}
    for name, (_, value) in TABLES.items():
        ds = read_response(raw[name])
        tables[name] = tidy(jsonstat2_to_frame(ds, value), value)
        labels[name] = str(ds.get("label", ""))
    return Parsed(tables, labels)


def write_csvs(tables: Mapping[str, pd.DataFrame], folder: Path) -> None:
    """The two CSVs that `ground_truth.load_psa` reads."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(folder / CSV_NAMES[name], index=False)


def to_ground_truth(tables: Mapping[str, pd.DataFrame], cfg: Config) -> pd.DataFrame:
    """Province x crop x quarter table with yields and quality flags."""
    with tempfile.TemporaryDirectory() as tmp:
        write_csvs(tables, Path(tmp))
        return load_psa(tmp, cfg)
