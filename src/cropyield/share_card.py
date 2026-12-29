"""Link preview image for the site (1200 x 630 px), shown when a page is shared.

The area shapes come from `app/data/units.geojson` and the headline counts from
`app/data/findings.json`. No forecast is shown, so the image stays true between updates.

Usage:
    python -m cropyield.share_card     # writes app/assets/share-card.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SIZE = (1200, 630)
GREEN, GOLD = "#17503a", "#f2b84b"
FILLS = ("#8fc3a4", "#b7d9c0", "#6fae8b", "#d3e8d6", "#a3cfb2", "#c4e0ca")
FONTS = ["Segoe UI", "DejaVu Sans"]


def headline(findings: dict) -> str:
    """The card's claim, from the findings; refuses to run if it is no longer true."""
    h = findings["headline"]
    if h["n_better_than_b2"] != 0:
        raise ValueError("a satellite model now beats the baseline: rewrite the card text")
    return (f"I tested {h['n_satellite_runs']} satellite and\nrainfall models.\n"
            "None clearly beat a\nsimple average.")


def rings(geometry: dict) -> list[np.ndarray]:
    """Outer rings of a Polygon or MultiPolygon."""
    polys = geometry["coordinates"]
    polys = [polys] if geometry["type"] == "Polygon" else polys
    return [np.asarray(p[0], dtype=float) for p in polys]


def draw(units: dict, findings: dict, out: Path) -> Path:
    """Draw the card: claim on the left, the six reporting areas on the right."""
    with plt.rc_context({"font.family": FONTS}):
        fig = plt.figure(figsize=(SIZE[0] / 100, SIZE[1] / 100), dpi=100, facecolor=GREEN)
        fig.text(.06, .85, "AniSight", color=GOLD, fontsize=27, weight="bold", va="center")
        for i, line in enumerate(headline(findings).split("\n")):  # even line spacing
            fig.text(.06, .635 - i * .095, line, color="white", fontsize=35, weight="bold",
                     va="baseline")
        fig.text(.06, .14, "Rice and corn yield forecasts for the Davao Region,\n"
                 "with honest ranges", color="#d3e8d6", fontsize=18, va="center",
                 linespacing=1.35)
        ax = fig.add_axes((.63, .04, .34, .92))
        singles = [f for f in units["features"] if len(f["properties"]["members"]) == 1]
        for f, fill in zip(singles, FILLS, strict=True):
            for ring in rings(f["geometry"]):
                ax.add_patch(Polygon(ring, facecolor=fill, edgecolor=GREEN, linewidth=1.4))
        ax.autoscale_view()
        ax.set_aspect(1 / np.cos(np.radians(np.mean(ax.get_ylim()))))
        ax.axis("off")
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, facecolor=GREEN, metadata={"Software": None})
        plt.close(fig)
    return out


def main() -> None:
    data = ROOT / "app" / "data"
    units, findings = (json.loads((data / n).read_text(encoding="utf-8"))
                       for n in ("units.geojson", "findings.json"))
    print(f"wrote {draw(units, findings, ROOT / 'app' / 'assets' / 'share-card.png')}")


if __name__ == "__main__":
    main()
