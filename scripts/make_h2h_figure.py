#!/usr/bin/env python3
"""Median wall times on H + CH4, from data/csv/h2h-matched.csv."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import figstyle  # noqa: E402

figstyle.apply()
import matplotlib.pyplot as plt  # noqa: E402

CSV = ROOT / "results" / "csv" / "h2h-matched.csv"
OUT = ROOT / "results" / "figures" / "fig-h2h-matched.pdf"
COLORS = {
    "spectral": figstyle.TEAL,
    "ipi-doc": figstyle.MAGENTA,
    "ipi-ms": figstyle.CORAL,
}
LABELS = {
    "spectral": "spectral",
    "ipi-doc": "i-PI example",
    "ipi-ms": "i-PI ladder",
}


def main():
    rows = []
    with CSV.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["family"] in COLORS and row["system"].startswith("H + CH4"):
                rows.append(row)
    fig, ax = plt.subplots(figsize=(figstyle.SINGLE, 2.4))
    for i, row in enumerate(rows):
        x = i
        y = float(row["wall_median_s"])
        lo = y - float(row["wall_q1_s"])
        hi = float(row["wall_q3_s"]) - y
        color = COLORS[row["family"]]
        meet = int(row.get("n_bar", row["n_success"])) == int(row["n"])
        ax.errorbar(
            x, y, yerr=[[lo], [hi]], fmt="o" if meet else "o",
            color=color, mfc=color if meet else "none", ms=6, capsize=2,
        )
        ax.text(x, y * 1.25, LABELS[row["family"]], ha="center", va="bottom", fontsize=6, color=color)
    ax.set_yscale("log")
    ax.set_ylabel("wall time (s)")
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([f"{r['key']} K" for r in rows], fontsize=6)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
