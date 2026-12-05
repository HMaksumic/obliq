"""Robust Rocchio per embedding on the real Writing-Style queries, style vs semantic embedders (STEB-style bars).

Bars: robust Rocchio nDCG@10 at budget 50 on all 512 real queries, simulated verifier at Sonnet's measured Writing
rates (gold accepted 87.3%, other authors' snippets 6.0%, filler 3.0%), from results/attribute_encoding_writing.json.
Robust Rocchio here is feedback.CANDIDATE_B without the Style-Embedding fusion, so every space is run alone.
Diamonds: the live Sonnet runs (run 3 LUAR-MUD, run 4 LUAR-CRUD; those include Style-Embedding at weight 0.05).

    python src/plot_rocchio_embeddings.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import ROOT

STYLE, SEMANTIC = "#257de0", "#f47230"  # categorical slots 1-2 (dataviz default palette, validated)
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e7e7e7"
ROWS = [  # (key in the json, label, kind)
    ("luar", "LUAR-MUD", "style"), ("luar_crud", "LUAR-CRUD", "style"),
    ("styledistance", "StyleDistance", "style"), ("style", "Style-Embedding", "style"),
    ("qwen3", "Qwen3-Embedding-0.6B", "semantic"),
]
LIVE = {"luar": 0.609, "luar_crud": 0.555}  # results/run3_robust_FROZEN.md, results/run4_luarcrud_FROZEN.md
OBLIQ_IR = 0.211  # best published system on Writing-Style (README)


def main():
    sp = json.load(open(ROOT / "results" / "attribute_encoding_writing.json"))["writing"]["spaces"]
    val = {k: sp[k]["wnoise"]["robust"] for k, _, _ in ROWS}
    alone = {k: sp[k]["first"][0] for k, _, _ in ROWS}
    rows = [r for r in ROWS if r[2] == "style"] + [None] + [r for r in ROWS if r[2] == "semantic"]
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    y, ticks = 0, []
    for r in rows:
        if r is None:
            y += 0.6
            continue
        k, lab, kind = r
        c = STYLE if kind == "style" else SEMANTIC
        ax.barh(y, val[k], height=0.66, color=c, edgecolor="white", linewidth=2)
        ax.text(val[k] + 0.008, y, f"{val[k]:.3f}", va="center", ha="left", color=INK, fontsize=10)
        ax.text(0.80, y, f"{alone[k]:.3f}", va="center", ha="right", color=INK2, fontsize=9)
        if k in LIVE:
            ax.plot(LIVE[k], y, marker="D", ms=8, color=INK, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        ticks.append((y, lab))
        y += 1
    best_style = max(val[k] for k, _, t in ROWS if t == "style")
    best_sem = max(val[k] for k, _, t in ROWS if t == "semantic")
    ax.axvline(best_style, color=STYLE, ls="--", lw=1.2, alpha=0.7)
    ax.axvline(best_sem, color=SEMANTIC, ls="--", lw=1.2, alpha=0.7)
    ax.axvline(OBLIQ_IR, color=INK2, ls=":", lw=1.2)
    ax.text(OBLIQ_IR + 0.004, y - 0.35, "OBLIQ-IR, best published (.211)", color=INK2, fontsize=8, va="center")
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
    h = [plt.Rectangle((0, 0), 1, 1, color=STYLE), plt.Rectangle((0, 0), 1, 1, color=SEMANTIC),
         plt.Line2D([], [], marker="D", ls="", color=INK, markeredgecolor="white", ms=7)]
    ax.legend(h, ["style / authorship embedder", "semantic embedder", "live Sonnet run"], loc="upper left",
              bbox_to_anchor=(0, -0.13), ncol=3, frameon=False, fontsize=9)
    fig.text(0.01, -0.08, "Bars: simulated verifier at Sonnet's measured Writing rates (gold 87.3% accepted, other "
             "authors 6.0%, filler 3.0%); robust Rocchio without the Style-Embedding fusion.\nDiamonds: live Sonnet 5.5 "
             "via Prime (runs 3 and 4, with Style-Embedding fused at 0.05).", fontsize=7.5, color=INK2, va="top")
    out = ROOT / "results" / "rocchio_by_embedding_writing.png"
    fig.savefig(out, dpi=170, bbox_inches="tight")
    print(out)
    for k, lab, kind in ROWS:
        print(f"{lab:22s} {kind:9s} alone {alone[k]:.3f}  robust (sim Sonnet) {val[k]:.3f}  live {LIVE.get(k, '')}")


if __name__ == "__main__":
    main()
