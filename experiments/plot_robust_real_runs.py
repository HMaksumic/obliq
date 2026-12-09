"""Embedding only (LUAR-MUD) vs robust Rocchio on three authorship benchmarks, live runs only (Sonnet 5.5 verifier,
budget 50 verdicts). One panel per metric.

Numbers, each a mean with a 95% CI that resamples authors (10,000 times):
  OBLIQ Writing  run 3, all 512 real queries, 55 authors (results/run3_robust_FROZEN.md). Robust CIs recomputed from
                 runs/writing/qac_live_run3_queries.jsonl; LUAR alone recomputed with qac_sim.exp0's scorer
                 (0.207 nDCG@10, as recorded); both author-clustered over gold groups
  AuthBench      English subset, 200 queries, 200 authors (results/authbench.md)
  CrossNews      our 399 x 10 article subsample, 399 queries, one per author (results/crossnews.md)

    python experiments/plot_robust_real_runs.py   # -> results/robust_real_runs.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "src")]  # experiments/, src/
from common import ROOT

DATASETS = [  # name, x-label detail
    ("OBLIQ Writing", "512 queries\n~9 gold each"),
    ("AuthBench", "200 queries\n1 gold each"),
    ("CrossNews", "399 queries, 9 gold each\n(our subsample)"),
]
SCORES = {  # metric -> system -> [(mean, lo, hi) per dataset, in DATASETS order]
    "nDCG@10": {
        "Embedding only (LUAR)": [(0.207, 0.177, 0.239), (0.178, 0.134, 0.226), (0.185, 0.164, 0.206)],
        "Robust Rocchio": [(0.609, 0.552, 0.663), (0.286, 0.231, 0.342), (0.384, 0.354, 0.416)],
    },
    "R@100": {
        "Embedding only (LUAR)": [(0.376, 0.337, 0.417), (0.475, 0.405, 0.545), (0.441, 0.413, 0.470)],
        "Robust Rocchio": [(0.678, 0.632, 0.723), (0.510, 0.440, 0.580), (0.543, 0.514, 0.573)],
    },
}
COLORS = {"Embedding only (LUAR)": "#84b9f3", "Robust Rocchio": "#1b64be"}  # blue ramp 250 / 550, validated --ordinal
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def main():
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11})
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), dpi=200, sharey=True)
    x = np.arange(len(DATASETS))
    w, gap = 0.34, 0.02
    for ax, (metric, systems) in zip(axes, SCORES.items()):
        for k, (sysname, vals) in enumerate(systems.items()):
            off = (k - 0.5) * (w + gap)
            mean = np.array([v[0] for v in vals])
            lo, hi = mean - np.array([v[1] for v in vals]), np.array([v[2] for v in vals]) - mean
            ax.bar(x + off, mean, w, color=COLORS[sysname], label=sysname, zorder=2)
            ax.errorbar(x + off, mean, yerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=1.1, capsize=3.5, zorder=3)
            for xi, v, h in zip(x + off, mean, hi):
                ax.text(xi, v + h + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=9.5, color=INK)
        ax.set_title(metric, loc="left", fontsize=12.5, color=INK, pad=8)
        ax.set_xticks(x, [f"{d[0]}\n\n" for d in DATASETS], fontsize=11, color=INK)
        for xi, d in zip(x, DATASETS):
            ax.text(xi, -0.07, d[1], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8.5,
                    color=INK2)
        ax.set_ylim(0, 0.82)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(axis="y", colors=INK2, length=0)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("Score", color=INK2)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, loc="upper right", ncol=2, fontsize=10, labelcolor=INK2,
               bbox_to_anchor=(0.985, 0.905))
    fig.text(0.012, 0.965, "Embedding only vs robust Rocchio on three authorship benchmarks (live runs)",
             fontsize=14, color=INK, ha="left", va="top")
    fig.text(0.012, 0.915, "Sonnet 5.5 verifier, 50 verdicts per query, LUAR-MUD first stage · bars: 95% CIs over authors",
             fontsize=9.5, color=INK2, ha="left", va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    out = ROOT / "results" / "robust_real_runs.png"
    fig.savefig(out, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
