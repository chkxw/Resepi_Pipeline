#!/usr/bin/env python3
"""Plot PPK trajectories from all 3 RESEPI datasets + raw GNSS bestpos on a map."""

import csv
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

DATASETS = [
    ("/tmp/ppk_1/ppk_trajectory.csv", "/tmp/resepi_parsed_1/gnss/bestpos.csv", "23-21-46", "tab:blue"),
    ("/tmp/ppk_2/ppk_trajectory.csv", "/tmp/resepi_parsed_2/gnss/bestpos.csv", "23-26-06", "tab:orange"),
    ("/tmp/ppk_3/ppk_trajectory.csv", "/tmp/resepi_parsed/gnss/bestpos.csv",   "23-35-52", "tab:green"),
]


def load_ppk(path):
    lats, lons, quals = [], [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            lats.append(float(row["lat"]))
            lons.append(float(row["lon"]))
            quals.append(int(row["quality"]))
    return np.array(lats), np.array(lons), np.array(quals)


def load_bestpos(path):
    lats, lons = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            lats.append(float(row["lat"]))
            lons.append(float(row["lon"]))
    return np.array(lats), np.array(lons)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    # Left: all PPK trajectories colored by dataset
    ax1 = axes[0]
    ax1.set_title("PPK Trajectories (all 3 datasets)")
    ax1.set_xlabel("Longitude")
    ax1.set_ylabel("Latitude")

    for ppk_path, bp_path, label, color in DATASETS:
        lats, lons, quals = load_ppk(ppk_path)
        # Fixed = solid, float = lighter
        fixed = quals == 1
        floatq = quals == 2
        if floatq.any():
            ax1.plot(lons[floatq], lats[floatq], '.', color=color, alpha=0.15, markersize=1)
        if fixed.any():
            ax1.plot(lons[fixed], lats[fixed], '.', color=color, alpha=0.8, markersize=2)
        # Plot line through all points for trajectory shape
        ax1.plot(lons, lats, '-', color=color, alpha=0.4, linewidth=0.5, label=f"{label} PPK ({len(lats)} pts)")

        # Overlay raw bestpos as large markers
        bp_lats, bp_lons = load_bestpos(bp_path)
        ax1.plot(bp_lons, bp_lats, 'D', color=color, markersize=6, markeredgecolor='black',
                 markeredgewidth=0.5, label=f"{label} raw GNSS ({len(bp_lats)} pts)")

    ax1.legend(fontsize=8, loc='best')
    ax1.set_aspect(1 / np.cos(np.radians(42.393)))
    ax1.grid(True, alpha=0.3)

    # Right: PPK colored by quality
    ax2 = axes[1]
    ax2.set_title("PPK Quality (all datasets)")
    ax2.set_xlabel("Longitude")
    ax2.set_ylabel("Latitude")

    qual_colors = {1: 'green', 2: 'orange', 5: 'red'}
    qual_labels = {1: 'Fixed (~2cm)', 2: 'Float (~20cm)', 5: 'Single (~2m)'}
    plotted_labels = set()

    for ppk_path, _, label, _ in DATASETS:
        lats, lons, quals = load_ppk(ppk_path)
        for q in [5, 2, 1]:  # plot worst first so best is on top
            mask = quals == q
            if not mask.any():
                continue
            lbl = qual_labels[q] if q not in plotted_labels else None
            plotted_labels.add(q)
            ax2.plot(lons[mask], lats[mask], '.', color=qual_colors[q],
                     alpha=0.5 if q == 2 else 0.8, markersize=2 if q == 1 else 1,
                     label=lbl)

    ax2.legend(fontsize=9, loc='best')
    ax2.set_aspect(1 / np.cos(np.radians(42.393)))
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    out = Path(__file__).parent / "ppk_trajectories.png"
    plt.savefig(out, dpi=200)
    print(f"Saved: {out}")
    plt.show()


if __name__ == "__main__":
    main()
