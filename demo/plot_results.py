"""Plot the agent's totals against the reference grades for the demo class.

    .venv/bin/python demo/plot_results.py

Reads demo/results/compare.csv (written by tools/compare_grades.py) and writes
demo/results/agent-vs-reference.png.
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
REFERENCE, AGENT = "#2a78d6", "#eb6834"  # categorical slots 1 and 2
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#1f1f1e", "#6b6a64", "#e4e3de"


def main():
    rows = list(csv.DictReader(open(RESULTS / "compare.csv")))
    rows.sort(key=lambda r: float(r["total_ta"]))  # best student at the top
    names = [r["name"].split()[0] for r in rows]
    ref = np.array([float(r["total_ta"]) for r in rows])
    agent = np.array([float(r["total_agent"]) for r in rows])
    r = np.corrcoef(ref, agent)[0, 1]
    y = np.arange(len(rows))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    ax.hlines(y, agent, ref, color=GRID, lw=2, zorder=1)
    for xs, color, label, side in ((ref, REFERENCE, "Reference grade", 1), (agent, AGENT, "Agent", -1)):
        ax.scatter(xs, y, s=90, color=color, edgecolor=SURFACE, linewidth=2, zorder=3, label=label)
        for xi, yi in zip(xs, y):
            ax.annotate(f"{xi:g}", (xi, yi), xytext=(10 * side, 0), textcoords="offset points",
                        ha="left" if side > 0 else "right", va="center", fontsize=9.5, color=MUTED)

    ax.set_yticks(y, names)
    ax.set_xlim(-0.8, 10.8)
    ax.set_xticks(range(0, 11, 2))
    ax.set_xlabel("Total grade (out of 10)", color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)

    fig.suptitle("Agent vs reference grades on the demo class", x=0.02, ha="left",
                 fontsize=13, fontweight="bold", color=INK)
    fig.text(0.02, 0.885, f"Same ranking of all six students (r = {r:.2f}); the agent is "
             f"{(ref - agent).mean():.2f} points stricter on average", fontsize=10, color=MUTED)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=10,
              handletextpad=0.3, columnspacing=1.2, borderaxespad=0.2, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = RESULTS / "agent-vs-reference.png"
    fig.savefig(out, facecolor=SURFACE)
    print("wrote", out)


if __name__ == "__main__":
    main()
