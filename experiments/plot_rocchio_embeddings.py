"""Robust Rocchio per embedding on the real Writing-Style queries, style vs semantic embedders (STEB-style bars).

Bars: live runs only. Robust Rocchio (feedback.CANDIDATE_B, Style-Embedding fused at 0.05) nDCG@10 at budget 50 on all
512 real queries, Sonnet 5.5 verifier via Prime; whiskers are 95% CIs resampling the 55 authors (10,000 times).
Sources: run 3 LUAR-MUD (results/run3_robust_FROZEN.md), run 4 LUAR-CRUD (results/run4_luarcrud_FROZEN.md), run 5
StyleDistance, Style-Embedding, Qwen3 (results/run5_embeddings_FROZEN.md). "Embedding alone" is each space's raw
cosine first stage on the same queries.

    python experiments/plot_rocchio_embeddings.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "src")]  # experiments/, src/
from common import ROOT

STYLE, SEMANTIC = "#257de0", "#f47230"  # categorical slots 1-2 (dataviz default palette, validated)
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e7e7e7"
ROWS = [  # (key in the json, label, kind)
    ("luar", "LUAR-MUD", "style"), ("luar_crud", "LUAR-CRUD", "style"),
    ("styledistance", "StyleDistance", "style"), ("style", "Style-Embedding", "style"),
    ("qwen3", "Qwen3-Embedding-0.6B", "semantic"),
]
LIVE = {  # robust nDCG@10 (mean, lo, hi) and embedding alone, author-clustered CIs (run5_embeddings_FROZEN.md table)
    "luar": ((0.609, 0.552, 0.663), 0.207), "luar_crud": ((0.555, 0.498, 0.610), 0.184),
    "styledistance": ((0.393, 0.346, 0.440), 0.110), "style": ((0.288, 0.248, 0.330), 0.076),
    "qwen3": ((0.239, 0.207, 0.275), 0.042),
}
OBLIQ_IR = 0.211  # best published system on Writing-Style (README)


def main():
    val = {k: LIVE[k][0][0] for k, _, _ in ROWS}
    alone = {k: LIVE[k][1] for k, _, _ in ROWS}
    rows = [r for r in ROWS if r[2] == "style"] + [None] + [r for r in ROWS if r[2] == "semantic"]
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    y, ticks = 0, []
    for r in rows:
        if r is None:
            y += 0.6
            continue
        k, lab, kind = r
        c = STYLE if kind == "style" else SEMANTIC
        _, lo, hi = LIVE[k][0]
        ax.barh(y, val[k], height=0.66, color=c, edgecolor="white", linewidth=2)
        ax.errorbar(val[k], y, xerr=[[val[k] - lo], [hi - val[k]]], fmt="none", ecolor=INK2, elinewidth=1.1,
                    capsize=3, zorder=3)
        ax.text(hi + 0.008, y, f"{val[k]:.3f}", va="center", ha="left", color=INK, fontsize=10)
        ax.text(0.80, y, f"{alone[k]:.3f}", va="center", ha="right", color=INK2, fontsize=9)
        ticks.append((y, lab))
        y += 1
    best_style = max(val[k] for k, _, t in ROWS if t == "style")
    best_sem = max(val[k] for k, _, t in ROWS if t == "semantic")
    ax.axvline(best_style, color=STYLE, ls="--", lw=1.2, alpha=0.7)
    ax.axvline(best_sem, color=SEMANTIC, ls="--", lw=1.2, alpha=0.7)
    ax.axvline(OBLIQ_IR, color=INK2, ls=":", lw=1.2)
    ax.text(OBLIQ_IR - 0.004, y - 0.35, "OBLIQ-IR, best published (.211)", color=INK2, fontsize=8, va="center", ha="right")
    ax.text(0.80, -0.75, "embedding alone", color=INK2, fontsize=8, ha="right", va="center")
    ax.set_ylim(y - 0.2, -1.1)
    ax.set_xlim(0, 0.82)
    ax.set_yticks([t for t, _ in ticks], [l for _, l in ticks], fontsize=10, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Robust Rocchio nDCG@10, 512 real Writing-Style queries, budget 50", color=INK, fontsize=10)
    ax.set_title("Robust Rocchio by embedding: style vs semantic", color=INK, fontsize=12, loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    h = [plt.Rectangle((0, 0), 1, 1, color=STYLE), plt.Rectangle((0, 0), 1, 1, color=SEMANTIC)]
    ax.legend(h, ["style / authorship embedder", "semantic embedder"], loc="upper left",
              bbox_to_anchor=(0, -0.13), ncol=2, frameon=False, fontsize=9)
    fig.text(0.01, -0.08, "All bars are live runs: Sonnet 5.5 verifier via Prime, robust Rocchio (CANDIDATE_B, "
             "Style-Embedding fused at 0.05), the same 512 queries and budget.\nWhiskers: 95% CIs over the 55 authors. "
             "Runs 3 (LUAR-MUD), 4 (LUAR-CRUD) and 5 (StyleDistance, Style-Embedding, Qwen3).", fontsize=7.5,
             color=INK2, va="top")
    out = ROOT / "results" / "rocchio_by_embedding_writing.png"
    fig.savefig(out, dpi=170, bbox_inches="tight")
    print(out)
    for k, lab, kind in ROWS:
        print(f"{lab:22s} {kind:9s} alone {alone[k]:.3f}  robust (live) {val[k]:.3f} {LIVE[k][0][1:]}")


if __name__ == "__main__":
    main()
