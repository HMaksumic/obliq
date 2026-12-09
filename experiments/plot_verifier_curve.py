"""Figures for results/verifier_curve.md, from runs/writing_synth2/rocchio_lab/verifier_curve.json.

    python experiments/plot_verifier_curve.py     # writes docs/img/verifier_curve.png and docs/img/verifier_errors.png

Eval split (100 synthetic queries). Colors: the dataviz reference palette's first three categorical slots,
one per system, kept the same in every panel (a gap is drawn in the color of the system it is measured against).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "runs" / "writing_synth2" / "rocchio_lab" / "verifier_curve.json"
OUT = ROOT / "docs" / "img"

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
ROBUST, LOOP, CASCADE = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({
    "font.size": 9.5, "font.family": "sans-serif", "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": GRID, "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False,
})


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)


def line(ax, x, y, c, label=None, ls="-", lo=None, hi=None, at=None, dy=0.0, ha="left"):
    """A series with optional CI band; direct label at x == at (None: legend only)."""
    if lo is not None:
        ax.fill_between(x, lo, hi, color=c, alpha=0.14, lw=0)
    ax.plot(x, y, linestyle=ls, color=c, lw=1.8, marker="o", ms=4.5, mec=SURFACE, mew=1.0, zorder=3, label=label,
            markevery=[i for i, v in enumerate(x) if float(v).is_integer()])
    if label and at is not None:
        i = x.index(at)
        ax.annotate(label, (x[i], y[i]), xytext=(6 if ha == "left" else -6, dy), textcoords="offset points",
                    ha=ha, va="center", color=INK, fontsize=9)


def sonnet_marker(ax, ytext):
    ax.axvline(1, color=INK2, lw=0.8, ls=(0, (2, 2)), zorder=1)
    ax.text(1.08, ytext, "Sonnet 5.5", color=INK2, fontsize=8.5, va="top")


def main():
    j = json.loads(SRC.read_text())
    rows = [w for w in j["rows"] if w["qset"] == "eval" and w["random_accept"] is None]
    diag = sorted((w for w in rows if w["miss_x"] == w["fa_x"]), key=lambda w: w["miss_x"])
    xs = [w["miss_x"] for w in diag]
    OUT.mkdir(parents=True, exist_ok=True)

    # ---- figure 1: scores and gaps along the error scale
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 3.9), gridspec_kw={"wspace": 0.28})
    for arm, c, lab in (("robust", ROBUST, "Robust Rocchio"), ("loop", LOOP, "Frozen loop"), ("cascade", CASCADE, "Cascade")):
        line(a, xs, [w[arm]["ndcg"] for w in diag], c, lab)
    a.legend(loc="upper right", frameon=False, handlelength=2.2, labelcolor=INK, borderaxespad=0.2)
    a.axhline(j["luar_alone_ndcg"]["eval"], color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    a.text(8, j["luar_alone_ndcg"]["eval"] + 0.012, "LUAR alone, no verifier", color=INK2, fontsize=8.5, ha="right")
    sonnet_marker(a, 0.69)
    a.set_ylim(0, 0.7)
    a.set_ylabel("nDCG@10")
    a.set_title("Scores fall as verifier errors grow")

    for key, c, lab, at, dy in (("robust-cascade", CASCADE, "Robust − cascade\n(value of feedback)", 0.5, 16),
                                ("robust-loop", LOOP, "Robust − frozen loop\n(robustness tweaks)", 3.0, 16)):
        line(b, xs, [w[key]["d"] for w in diag], c, lab, lo=[w[key]["lo"] for w in diag],
             hi=[w[key]["hi"] for w in diag], at=at, dy=dy)
    b.axhline(0, color=INK2, lw=1)
    sonnet_marker(b, 0.215)
    b.set_ylim(-0.04, 0.22)
    b.set_ylabel("Paired nDCG@10 difference (95% CI)")
    b.set_title("Feedback pays more as the verifier improves")
    for ax in (a, b):
        style(ax)
        ax.set_xlim(-0.2, 8.3)
        ax.set_xticks([0, 1, 2, 3, 4, 6, 8], ["0\nperfect", "1", "2", "3", "4", "6", "8"])
        ax.set_xlabel("Verifier error rate, as a multiple of Sonnet 5.5's")
    fig.text(0.01, -0.07, "Simulated verifier on 100 held-out synthetic queries (20 noise seeds), budget 50 judgments. "
             "Sonnet 5.5 = 10.6% misses, 3.8% false alarms on the cascade's candidates.", color=INK2, fontsize=8)
    fig.savefig(OUT / "verifier_curve.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---- figure 2: misses vs false alarms
    def path(cond):
        r = sorted((w for w in rows if cond(w)), key=lambda w: max(w["miss_x"], w["fa_x"]))
        return [max(w["miss_x"], w["fa_x"]) for w in r], r

    paths = {"Misses only": path(lambda w: w["fa_x"] == 0), "False alarms only": path(lambda w: w["miss_x"] == 0)}
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 3.7), gridspec_kw={"wspace": 0.28})
    labels = {"loop-cascade": (("Misses only", 4.0, 12, "left"), ("False alarms only", 4.0, -16, "right")),
              "robust-loop": (("Misses only", 4.0, 12, "left"), ("False alarms only", 4.0, 12, "left"))}
    for ax, key, c, title in ((a, "loop-cascade", CASCADE, "Frozen loop − cascade: false alarms hurt most"),
                              (b, "robust-loop", LOOP, "Robust − frozen loop: fixes false alarms only")):
        for name, at, dy, ha in labels[key]:
            x, r = paths[name]
            ls = "-" if name.startswith("False") else (0, (5, 2.5))
            line(ax, x, [w[key]["d"] for w in r], c, name, ls=ls, lo=[w[key]["lo"] for w in r],
                 hi=[w[key]["hi"] for w in r], at=at, dy=dy, ha=ha)
        ax.axhline(0, color=INK2, lw=1)
        style(ax)
        ax.set_xlim(-0.2, 8.6)
        ax.set_xticks([0, 1, 2, 4, 8], ["0\nperfect", "1", "2", "4", "8"])
        ax.set_xlabel("That error's rate, as a multiple of Sonnet 5.5's")
        ax.set_ylabel("Paired nDCG@10 difference (95% CI)")
        ax.set_title(title)
    a.set_ylim(-0.03, 0.2)
    b.set_ylim(-0.03, 0.09)
    fig.text(0.01, -0.07, "Other error held at zero. Sonnet's rates: 10.6% misses, 3.7% false alarms; 8× = 84% misses or "
             "29% false alarms. 100 held-out synthetic queries, 10 noise seeds.", color=INK2, fontsize=8)
    fig.savefig(OUT / "verifier_errors.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / "verifier_curve.png", OUT / "verifier_errors.png")


if __name__ == "__main__":
    main()
