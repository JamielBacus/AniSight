"""Tests for cropyield.share_card (link preview image)."""
from __future__ import annotations

import json

import pytest

from cropyield import share_card as sc

DATA = sc.ROOT / "app" / "data"


def _load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def test_headline_uses_the_findings_and_refuses_an_outdated_claim():
    f = _load("findings.json")
    assert str(f["headline"]["n_satellite_runs"]) in sc.headline(f)
    f["headline"]["n_better_than_b2"] = 1
    with pytest.raises(ValueError, match="rewrite"):
        sc.headline(f)


def test_card_has_the_size_link_previews_expect(tmp_path):
    out = sc.draw(_load("units.geojson"), _load("findings.json"), tmp_path / "card.png")
    head = out.read_bytes()[:24]
    assert head[1:4] == b"PNG"
    assert (int.from_bytes(head[16:20]), int.from_bytes(head[20:24])) == sc.SIZE
