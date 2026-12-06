"""Four slides on parts E and D (judge ladder, Sonnet-trained Qwen, final rerank), from results/judges/*.json.

    python make_judge_slides.py      # -> docs/judge_slides.pptx, charts in docs/img/judge_*.png
"""
import json
from pathlib import Path

import matplotlib
import matplotlib.ticker  # noqa: F401

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.util import Inches, Pt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "judges"
IMG = ROOT / "docs" / "img"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MINE, OTHER, CLAUDE = "#257de0", "#b8b8b8", "#f47230"  # categorical slots 1 and 2, plus a neutral for context
LUAR = 0.257
TOTAL_PRIME = 158 + 4.59 + 25.24  # through the real Gemma/Haiku runs, + synthetic and real reranks over my Qwen

plt.rcParams.update({"font.size": 13, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK, "axes.edgecolor": GRID, "font.family": "sans-serif"})


def r(tag):
    return json.load(open(RES / f"{tag}_eval.json"))


def ladder_chart():
    rows = [("Qwen3-8B, untrained", "qwen8b-base", OTHER), ("Qwen3.5-9B", "qwen35-9b", OTHER),
            ("Llama-3.3-70B", "llama33-70b", OTHER), ("Gemma-4-26B", "gemma4-26b", OTHER),
            ("Claude Haiku 4.5", "haiku45", CLAUDE), ("Gemma-4-31B", "gemma4-31b", OTHER),
            ("Sonnet-trained Qwen3-8B (mine)", "qwen8b-distill", MINE),
            ("Claude Sonnet 5.5 (team's judge)", "sonnet55", CLAUDE), ("Claude Opus 5.5", "opus55", CLAUDE)]
    vals = [r(t)["arms"]["robust"]["ndcg10"][0] for _, t, _ in rows]
    fig, ax = plt.subplots(figsize=(11, 5.6), dpi=200)
    y = range(len(rows))
    ax.barh(y, vals, color=[c for *_, c in rows], height=0.62, edgecolor="white", linewidth=2)
    for i, v in enumerate(vals):
        ax.text(v + 0.008, i, f"{v:.2f}", va="center", fontsize=12, color=INK)
    ax.axvline(LUAR, color=INK2, lw=1.5, ls=(0, (4, 3)))
    ax.text(LUAR + 0.005, len(rows) - 0.45, "no judge (LUAR alone) 0.257", color=INK2, fontsize=11)
    ax.set_yticks(list(y), [n for n, *_ in rows])
    ax.set_xlim(0, 0.66)
    ax.set_xlabel("nDCG@10, robust Rocchio loop (100 synthetic eval queries)")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=OTHER, label="open models"), Patch(color=CLAUDE, label="Claude"),
                       Patch(color=MINE, label="my fine-tuned Qwen3-8B")], loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(IMG / "judge_ladder.png")
    plt.close(fig)


def qwen_chart():
    steps = [("Qwen3-8B\nuntrained", "qwen8b-base", OTHER), ("Claude\nHaiku 4.5", "haiku45", CLAUDE),
             ("Gemma-4-31B", "gemma4-31b", OTHER), ("Qwen3-8B\ntrained on\nSonnet's answers", "qwen8b-distill", MINE),
             ("Sonnet 5.5\nitself", "sonnet55", CLAUDE)]
    vals = [r(t)["arms"]["robust"]["ndcg10"][0] for _, t, _ in steps]
    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=200)
    x = range(len(steps))
    ax.bar(x, vals, color=[c for *_, c in steps], width=0.6, edgecolor="white", linewidth=2)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=13, color=INK)
    ax.axhline(LUAR, color=INK2, lw=1.5, ls=(0, (4, 3)))
    ax.text(-0.45, LUAR + 0.01, "no judge 0.257", color=INK2, fontsize=11)
    ax.set_xticks(list(x), [n for n, *_ in steps], fontsize=11.5)
    ax.set_ylim(0, 0.6)
    ax.set_ylabel("nDCG@10, robust Rocchio loop")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(IMG / "judge_qwen_steps.png")
    plt.close(fig)


def rerank_chart():
    """Gain of each rerank over the loop alone, paired 95% CI, zero baseline."""
    loops = [("Sonnet loop", "sonnet55"), ("Opus loop", "opus55")]
    names = [("rerank, free reorder", "free", "#8fbcef"), ("rerank, judge's yes kept on top", "verdicts", MINE)]
    fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=200)
    w = 0.34
    for j, (lname, tag) in enumerate(loops):
        d = json.load(open(RES / f"rerank_{tag}_robust_claude-sonnet-5.5-medium_k30_eval.json"))["systems"]
        for i, (lab, key, c) in enumerate(names):
            m, lo, hi = d[key]["minus_loop"]
            x = j + (i - 0.5) * w
            ax.bar(x, m, w * 0.9, color=c, edgecolor="white", linewidth=2, label=lab if j == 0 else None)
            ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], color=INK, capsize=5, lw=1.4)
            ax.text(x, hi + 0.003, f"{m:+.3f}", ha="center", fontsize=12, color=INK)
    ax.axhline(0, color=INK2, lw=1.2)
    ax.set_xticks([0, 1], [l for l, _ in loops])
    ax.set_ylim(-0.035, 0.07)
    ax.set_ylabel("nDCG@10 gain over the loop alone")
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", fontsize=11)
    ax.text(1.55, -0.032, "black bars: 95% CI over 100 queries; touching 0 = not significant", ha="right",
            fontsize=9.5, color=INK2)
    fig.tight_layout()
    fig.savefig(IMG / "judge_rerank.png")
    plt.close(fig)


def pipeline_chart():
    """The pipeline as boxes: what stays fixed (gray), what I swap (blue), what I add at the end (blue outline)."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(12.4, 2.6), dpi=200)
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 2.75)
    ax.axis("off")
    boxes = [(0.1, "Query post", "by an unknown\nauthor", "#f1f1f1", INK),
             (2.55, "LUAR", "finds 50 candidate\nposts", "#f1f1f1", INK),
             (5.0, "JUDGE (LLM)", "same author? yes/no\nPart E: I swap this", MINE, "white"),
             (7.45, "Feedback loop", "robust Rocchio,\n5 rounds of 10", "#f1f1f1", INK),
             (9.9, "Final rerank", "Part D: I add this\n→ top 10", "white", MINE)]
    for x, head, sub, fc, tc in boxes:
        ax.add_patch(FancyBboxPatch((x, 0.45), 2.15, 1.7, boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc,
                                    ec=MINE if fc in (MINE, "white") else "#d0d0d0", lw=2))
        ax.text(x + 1.075, 1.62, head, ha="center", va="center", fontsize=15, weight="bold", color=tc)
        ax.text(x + 1.075, 0.98, sub, ha="center", va="center", fontsize=11.5, color=tc)
    for x in (2.3, 4.75, 7.2, 9.65):
        ax.annotate("", xy=(x + 0.22, 1.3), xytext=(x, 1.3), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.8))
    ax.annotate("", xy=(6.07, 2.2), xytext=(8.5, 2.2),
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.5, connectionstyle="arc3,rad=0.12"))
    ax.text(7.3, 2.47, "each round: the yes answers steer a new search, whose posts go back to the judge", ha="center", fontsize=10.5, color=INK2)
    fig.tight_layout(pad=0.2)
    fig.savefig(IMG / "judge_pipeline.png")
    plt.close(fig)


# ---------------------------------------------------------------- real queries (512, frozen run)

REAL = ROOT / "results" / "judges" / "real_summary.json"
# Sonnet 5.5 + the same three arms on the same 512 queries: Hamza's run 3 (results/run3_robust_FROZEN.md),
# reported there without author CIs for the cascade and loop; not replayed here.
SONNET_RUN3 = {"cascade": (0.382, 0.388), "loop": (0.562, 0.617), "robust": (0.609, 0.678), "usd": 69.11,
               "miss": 0.106, "false_alarm": 0.030, "precision": 0.618}
REAL_JUDGES = [("qwen8b-base", "Qwen3-8B, untrained", OTHER), ("haiku45", "Claude Haiku 4.5", CLAUDE),
               ("gemma4-31b", "Gemma-4-31B", OTHER), ("qwen8b-distill", "Sonnet-trained Qwen3-8B (mine)", MINE)]
ARMS = [("cascade", "Cascade (judge LUAR's top 50)", "#b7d3f4"), ("loop", "Frozen loop (2 × 25)", "#6aa5e9"),
        ("robust", "Robust Rocchio (5 × 10)", "#1f5fae")]


def head(fig, t, sub):
    fig.text(0.012, 0.975, t, fontsize=17, color=INK, va="top")
    fig.text(0.012, 0.915, sub, fontsize=11.5, color=INK2, va="top")


def clean(ax, keep=("bottom",)):
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(s in keep)
    ax.set_axisbelow(True)


def real_ladder_chart(R):
    """Friend-style horizontal bars: robust nDCG@10 with author CIs, cascade value in a right-hand column."""
    rows = [(n, R["judges"][t]["robust"]["ndcg10"], R["judges"][t]["cascade"]["ndcg10"][0], c)
            for t, n, c in REAL_JUDGES]
    rows.append(("Claude Sonnet 5.5 (team's judge, run 3)", (SONNET_RUN3["robust"][0], None, None),
                 SONNET_RUN3["cascade"][0], CLAUDE))
    fig, ax = plt.subplots(figsize=(12, 5.4), dpi=200)
    fig.subplots_adjust(left=0.30, right=0.95, top=0.80, bottom=0.17)
    head(fig, "Same loop, only the judge changes: 512 real OBLIQ Writing queries",
         "Robust Rocchio, LUAR-MUD first stage, 50 judgments per query · bars: 95% CIs over the 55 authors")
    for i, (n, (m, lo, hi), casc, c) in enumerate(rows):
        hatch = None
        ax.barh(i, m, color=c, height=0.62, edgecolor="white", linewidth=2, hatch=hatch)
        end = m
        if lo is not None:
            ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], color="#555555", capsize=5, lw=1.4)
            end = hi
        ax.text(end + 0.01, i, f"{m:.3f}", va="center", fontsize=14, color=INK)
        ax.text(0.80, i, f"{casc:.3f}", va="center", ha="right", fontsize=12, color=INK2)
    ax.text(0.80, len(rows) - 0.35, "cascade", ha="right", fontsize=10.5, color=INK2)
    luar = R["luar"]["ndcg10"][0]
    ax.axvline(luar, color=INK2, lw=1.4, ls=(0, (2, 2)))
    ax.text(luar + 0.006, -0.62, f"LUAR alone, no judge ({luar:.3f})", fontsize=10.5, color=INK2)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=12.5)
    ax.set_xlim(0, 0.8)
    ax.set_ylim(-0.75, len(rows) - 0.2)
    ax.set_xlabel("nDCG@10, robust Rocchio")
    clean(ax)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID)
    fig.text(0.30, 0.012, "Sonnet: Hamza's run 3 on the same 512 queries (not re-run; author CI not recomputed).",
             fontsize=9.5, color=INK2)
    fig.savefig(IMG / "judge_real_ladder.png")
    plt.close(fig)


def real_arms_chart(R):
    """Friend-style grouped bars: cascade / frozen loop / robust per judge, nDCG@10 and R@100 panels."""
    judges = [(n.replace(" (mine)", "\n(mine)").replace("Qwen3-8B, untrained", "Qwen3-8B\nuntrained")
               .replace("Claude Haiku 4.5", "Haiku 4.5").replace("Sonnet-trained Qwen3-8B", "Sonnet-trained\nQwen3-8B"),
               R["judges"][t]) for t, n, _ in REAL_JUDGES]
    judges.append(("Sonnet 5.5\n(run 3)", None))
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.6), dpi=200)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.78, bottom=0.17, wspace=0.12)
    head(fig, "The loop helps with every judge, and helps more the better the judge",
         "512 real OBLIQ Writing queries, 50 judgments per query · bars: 95% CIs over the 55 authors")
    w = 0.26
    for k, (ax, met, lab) in enumerate(zip(axs, ("ndcg10", "r100"), ("nDCG@10", "R@100"))):
        for j, (n, J) in enumerate(judges):
            for i, (arm, alab, c) in enumerate(ARMS):
                x = j + (i - 1) * w
                if J is None:
                    m, lo, hi = SONNET_RUN3[arm][k], None, None
                else:
                    m, lo, hi = J[arm][met]
                ax.bar(x, m, w * 0.92, color=c, edgecolor="white", linewidth=1.5,
                       label=alab if j == 0 else None)
                top = m
                if lo is not None:
                    ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], color="#555555", capsize=3, lw=1.1)
                    top = hi
                if arm == "robust":
                    ax.text(x, top + 0.012, f"{m:.2f}", ha="center", fontsize=10.5, color=INK)
        base = R["luar"][met][0]
        ax.axhline(base, color=INK2, lw=1.3, ls=(0, (2, 2)))
        ax.text(-0.45, base + 0.012, f"LUAR alone {base:.3f}", ha="left", fontsize=10, color=INK2)
        ax.set_title(lab, loc="left", fontsize=14, color=INK)
        ax.set_xticks(range(len(judges)), [n for n, _ in judges], fontsize=10.5)
        ax.set_ylim(0, 0.75)
        clean(ax)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="y", color=GRID)
    axs[1].legend(frameon=False, loc="upper left", fontsize=10.5)
    fig.savefig(IMG / "judge_real_arms.png")
    plt.close(fig)


def real_errors_chart(R):
    """Each judge's misses (gold it said no to) and false alarms (wrong posts it said yes to) on the cascade."""
    rows = [(n.replace(" (mine)", ""), R["judges"][t]) for t, n, _ in REAL_JUDGES]
    rows.append(("Claude Sonnet 5.5 (run 3)", SONNET_RUN3))
    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=200)
    fig.subplots_adjust(left=0.36, right=0.97, top=0.72, bottom=0.08)
    head(fig, "What each judge gets wrong on real text",
         "Judging LUAR's top 50 for each of the 512 real queries")
    h = 0.36
    for i, (n, J) in enumerate(rows):
        for k, (key, lab, c) in enumerate((("miss", "misses: true posts it rejected", "#1f5fae"),
                                           ("false_alarm", "false alarms: wrong posts it accepted", CLAUDE))):
            y = i + (0.5 - k) * h
            v = J[key]
            ax.barh(y, v, h * 0.9, color=c, edgecolor="white", linewidth=1.5, label=lab if i == 0 else None)
            ax.text(v + 0.01, y, f"{v:.0%}", va="center", fontsize=11, color=INK)
    ax.set_yticks(range(len(rows)), [n for n, _ in rows], fontsize=12)
    ax.set_xlim(0, 1.08)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    clean(ax)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=1, fontsize=10.5)
    fig.savefig(IMG / "judge_real_errors.png")
    plt.close(fig)


def real_rerank_chart(R):
    """Gain of the final rerank over the loop alone, on the real queries (author CIs), next to synthetic."""
    rr = R["reranks"].get("qwen8b-distill")
    syn = json.load(open(RES / "rerank_qwen8b-distill_robust_claude-sonnet-5.5-medium_k30_eval.json"))["systems"]
    fig, ax = plt.subplots(figsize=(7.4, 5.2), dpi=200)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.80, bottom=0.12)
    head(fig, "Final Sonnet rerank on top of my Qwen judge",
         "Robust Rocchio's top 30, one Sonnet call per query · 95% CIs")
    names = [("free reorder", "free", "#8fbcef"), ("judge's yes kept on top", "verdicts", MINE)]
    groups = [("100 synthetic queries", {k: syn[k]["minus_loop"] for _, k, _ in names})]
    if rr:
        groups.append((f"{rr['n']} real queries", {k: rr[f"{k}_minus_loop"] for _, k, _ in names}))
    w = 0.34
    for j, (gl, d) in enumerate(groups):
        for i, (lab, key, c) in enumerate(names):
            m, lo, hi = d[key]
            x = j + (i - 0.5) * w
            ax.bar(x, m, w * 0.9, color=c, edgecolor="white", linewidth=2, label=lab if j == 0 else None)
            ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], color="#555555", capsize=5, lw=1.4)
            ax.text(x, hi + 0.004, f"{m:+.3f}", ha="center", fontsize=12.5, color=INK)
    ax.axhline(0, color=INK2, lw=1.2)
    ax.set_xticks(range(len(groups)), [g for g, _ in groups], fontsize=12)
    ax.set_ylabel("nDCG@10 gain over the loop alone")
    clean(ax, keep=())
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, loc="upper left", fontsize=11)
    fig.savefig(IMG / "judge_real_rerank.png")
    plt.close(fig)


# ---------------------------------------------------------------- slides

def text(slide, x, y, w, h, paras, size=16):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, p in enumerate(paras):
        bold = p.startswith("**")
        p = p.strip("*")
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.space_after = Pt(6)
        run = para.add_run()
        run.text = p
        run.font.size = Pt(size)
        run.font.name = "Arial"
        run.font.bold = bold
        run.font.color.rgb = RGBColor(0x19, 0x19, 0x19)
    return tb


def title(slide, t, sub=None):
    text(slide, 0.5, 0.3, 12.3, 0.8, [f"**{t}"], 30)
    if sub:
        tb = text(slide, 0.5, 1.0, 12.3, 0.5, [sub], 16)
        tb.text_frame.paragraphs[0].runs[0].font.color.rgb = RGBColor(0x66, 0x66, 0x66)


def table(slide, x, y, w, rows, colw, size=13):
    t = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                               Inches(0.36 * len(rows))).table
    for j, cw in enumerate(colw):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.cell(i, j)
            c.text = v
            for p in c.text_frame.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(size)
                    run.font.name = "Arial"
                    run.font.bold = i == 0
    return t


def slides(R):
    p = Presentation()
    p.slide_width, p.slide_height = Inches(13.333), Inches(7.5)
    blank = p.slide_layouts[6]

    s = p.slides.add_slide(blank)
    title(s, "Does a better judge make better search?",
          "Parts E + D, OBLIQ Writing-Style: tuned on synthetic queries, then one frozen run on the 512 real ones - Alain")
    s.shapes.add_picture(str(IMG / "judge_pipeline.png"), Inches(0.45), Inches(1.6), width=Inches(12.4))
    text(s, 0.5, 4.45, 6.2, 2.9, [
        "**What I ran",
        "E1  Swapped in 10 judges, from 8B open models to Claude Opus",
        "E2  Fine-tuned Qwen3-8B on Tinker using Sonnet's answers (synthetic queries)",
        "D   Added a final Sonnet rerank of the loop's top 30",
    ], 16)
    text(s, 7.0, 4.45, 5.9, 2.9, [
        "**How it is scored",
        "100 synthetic eval queries, nDCG@10 (how good the top 10 is), paired 95% confidence intervals.",
        "Everything else held fixed: same retriever, loop, prompt, 50 judgments per query.",
        "No real test query used for training or any choice.",
        "Then one frozen run on all 512 real queries (slides 5-9).",
    ], 16)

    s = p.slides.add_slide(blank)
    title(s, "Result 1: the judge is the biggest lever",
          "Same loop, only the judge changes: 0.11 → 0.57. Weak judges are worse than no judge at all.")
    s.shapes.add_picture(str(IMG / "judge_ladder.png"), Inches(0.3), Inches(1.6), width=Inches(8.6))
    text(s, 9.1, 1.7, 3.9, 5.5, [
        "**Takeaways",
        "Weak judges (untrained Qwen, Qwen-9B, Llama-70B) push wrong posts to the top: below LUAR alone.",
        "The loop's gain over the cascade grows with the judge: +0.02 (weak) → +0.10 Sonnet → +0.13 Opus.",
        "Hamza's simulated curve predicts Sonnet, Opus, Haiku, Gemma-31B within ~0.03.",
    ], 15)

    s = p.slides.add_slide(blank)
    title(s, "Result 2: a small Qwen trained on Sonnet's answers",
          "Qwen3-8B on Tinker, trained on Sonnet's yes/no labels for 400 extra synthetic queries")
    s.shapes.add_picture(str(IMG / "judge_qwen_steps.png"), Inches(0.3), Inches(1.6), width=Inches(7.0))
    text(s, 7.6, 1.7, 5.4, 5.5, [
        "**How",
        "Sonnet judged LUAR's top 50 for 400 synthetic queries → 20,000 labelled pairs ($34).",
        "Fine-tuned Qwen3-8B (LoRA, 38 min on Tinker) on those labels; yes-threshold picked on the 100 tune queries.",
        "Queries' authors are separate from the eval queries' authors.",
        "**Result",
        "Beats Haiku 4.5 (+0.095) and Gemma-4-31B (+0.078), both significant.",
        "0.074 behind Sonnet: closes 82% of the gap from untrained.",
        "Main weakness: 2x Sonnet's false alarms (7.7% vs 3.6%).",
    ], 15)

    s = p.slides.add_slide(blank)
    title(s, "Part D: a final rerank of the loop's results",
          "One Sonnet call reorders the loop's top 30. It helps only if the judge's yes answers stay on top.")
    s.shapes.add_picture(str(IMG / "judge_rerank.png"), Inches(0.3), Inches(1.6), width=Inches(6.4))
    text(s, 6.9, 1.55, 6.1, 4.4, [
        "**How it works",
        "1. The loop ends with a ranked list: judge's yes posts first, then unjudged, then no.",
        "2. Take its top 30, shuffle them, send them + the query to Sonnet in one prompt.",
        "3. Sonnet ranks them by \"how likely same author\" (team's run-1 listwise prompt).",
        "**Why top 30 (my choice, not tuned)",
        "Only the top 10 are scored; a 30-post window lets good posts from ranks 11-30 move up.",
        "**Result (robust Rocchio loop, 100 queries)",
        "Yes kept on top: Sonnet loop 0.509 → 0.536, Opus loop 0.572 → 0.594, both significant.",
        "Free reorder: not significant. One call shouldn't overrule 50 careful judgments.",
    ], 13.5)
    text(s, 6.9, 6.1, 6.1, 1.2, [
        "**Total cost: ~$115 of $300 Prime (ladder $71, Sonnet labels $35, reranks $9) + ~58M Tinker tokens.",
    ], 13)

    J, rr = R["judges"], R["reranks"].get("qwen8b-distill")
    d, g, h, b = (J[t]["robust"]["ndcg10"][0] for t in ("qwen8b-distill", "gemma4-31b", "haiku45", "qwen8b-base"))

    s = p.slides.add_slide(blank)
    title(s, "On the 512 real queries: same order, Sonnet pulls ahead",
          "Frozen run: every setting picked on synthetic data, written down and approved before the first real query")
    s.shapes.add_picture(str(IMG / "judge_real_ladder.png"), Inches(0.4), Inches(1.5), width=Inches(9.0))
    text(s, 9.6, 1.6, 3.5, 5.6, [
        "**Takeaways",
        f"My Sonnet-trained Qwen is the best non-Sonnet judge: +{d - g:.3f} over Gemma-31B, +{d - h:.3f} over Haiku "
        "(paired, both significant).",
        f"Untrained Qwen ({b:.3f}) is far below LUAR alone: a bad judge is worse than none.",
        f"Sonnet is {SONNET_RUN3['robust'][0] - d:.2f} ahead here vs 0.07 on synthetic. It may know some of the "
        "real (public) authors; this run can't tell.",
    ], 14)

    s = p.slides.add_slide(blank)
    title(s, "Every judge gains from the loop; better judges gain more",
          "Cascade = judge LUAR's top 50 once; frozen loop and robust Rocchio feed the yes answers back into search")
    s.shapes.add_picture(str(IMG / "judge_real_arms.png"), Inches(0.35), Inches(1.5), width=Inches(12.6))
    text(s, 0.5, 6.55, 12.4, 0.9, [
        f"Robust − cascade: +{J['qwen8b-distill']['robust']['ndcg10'][0] - J['qwen8b-distill']['cascade']['ndcg10'][0]:.3f} "
        f"my Qwen · +{J['gemma4-31b']['robust']['ndcg10'][0] - J['gemma4-31b']['cascade']['ndcg10'][0]:.3f} Gemma · "
        f"+{J['haiku45']['robust']['ndcg10'][0] - J['haiku45']['cascade']['ndcg10'][0]:.3f} Haiku · "
        "+0.227 Sonnet (all significant). Haiku's cascade is even below LUAR alone: it rejects 59% of the true posts.",
    ], 13.5)

    s = p.slides.add_slide(blank)
    title(s, "Why my Qwen trails Sonnet: too many yes answers",
          "Its yes-threshold (0.6) was picked on synthetic blog posts and kept frozen")
    s.shapes.add_picture(str(IMG / "judge_real_errors.png"), Inches(0.35), Inches(1.5), width=Inches(7.6))
    text(s, 8.2, 1.6, 4.9, 5.6, [
        "**Two kinds of error",
        "Miss: a post by the same author that the judge rejects; the loop never learns from it.",
        "False alarm: a wrong post the judge accepts; it gets pushed to the top and steers search the wrong way.",
        "**My Qwen",
        f"Finds {1 - J['qwen8b-distill']['miss']:.0%} of the true posts (as many as Sonnet), but says yes to "
        f"{J['qwen8b-distill']['false_alarm']:.0%} of wrong ones (7.7% on synthetic, 3% for Sonnet).",
        "Robust Rocchio absorbs part of that noise: its gain over the frozen loop is largest for my Qwen (+0.051).",
        "**Next",
        "Re-pick the threshold on more realistic synthetic text (not on real queries).",
    ], 13.5)

    s = p.slides.add_slide(blank)
    title(s, "Part D on real queries: a Sonnet rerank on top of my Qwen",
          "Hamza's Sonnet verdicts are not shared yet, so the rerank runs on my Qwen's loop (plan addendum, written first)")
    s.shapes.add_picture(str(IMG / "judge_real_rerank.png"), Inches(0.35), Inches(1.5), width=Inches(7.0))
    if rr:
        res = [f"Loop alone {rr['loop'][0]:.3f} → yes kept on top {rr['verdicts'][0]:.3f} "
               f"({rr['verdicts_minus_loop'][0]:+.3f} [{rr['verdicts_minus_loop'][1]:+.3f}, {rr['verdicts_minus_loop'][2]:+.3f}]).",
               f"Free reorder: {rr['free'][0]:.3f} ({rr['free_minus_loop'][0]:+.3f} "
               f"[{rr['free_minus_loop'][1]:+.3f}, {rr['free_minus_loop'][2]:+.3f}]).",
               f"Cost ${rr['usd']:.2f} for {rr['n']} queries (${rr['usd'] / rr['n']:.3f} per query).",
               f"**So: my 8B judge + one Sonnet call per query reaches {rr['verdicts'][0]:.3f}, "
               f"vs {SONNET_RUN3['robust'][0]:.3f} with Sonnet judging all 50 posts.",
               "Caveat: the reranker is Sonnet, so it may also recognise some real authors."]
    else:
        res = ["Running."]
    text(s, 7.6, 1.6, 5.5, 5.6, [
        "**How",
        "Take the robust loop's top 30, shuffle, send them with the query to Sonnet 5.5 in one prompt.",
        "Sonnet orders them by how likely each is the same author. Primary version: the judge's yes posts stay "
        "on top, Sonnet orders within each group.",
        "Same settings as on synthetic (top 30, same prompt): nothing re-tuned.",
        f"**Result ({rr['n'] if rr else 512} real queries, CIs over authors)",
        *res,
    ], 13.5)

    s = p.slides.add_slide(blank)
    title(s, "What it cost", "Prime Intellect gateway budget: $300. Tinker (fine-tuning and Qwen inference) is billed separately.")
    rows = [["Judge (512 real queries)", "Robust nDCG@10", "Runs on", "Cost, 512 queries", "Per query"],
            ["Qwen3-8B, untrained", f"{b:.3f}", "Tinker", "61M tokens", "120k tokens"],
            ["Claude Haiku 4.5", f"{h:.3f}", "Prime", f"${J['haiku45']['usd']:.2f}", f"${J['haiku45']['usd'] / 512:.3f}"],
            ["Gemma-4-31B", f"{g:.3f}", "Prime", f"${J['gemma4-31b']['usd']:.2f}", f"${J['gemma4-31b']['usd'] / 512:.3f}"],
            ["Sonnet-trained Qwen3-8B (mine)", f"{d:.3f}", "Tinker", "55M tokens (+$34 one-off labels)", "107k tokens"],
            ["Claude Sonnet 5.5 (run 3, Hamza)", f"{SONNET_RUN3['robust'][0]:.3f}", "Prime", f"${SONNET_RUN3['usd']:.2f}",
             f"${SONNET_RUN3['usd'] / 512:.3f}"]]
    if rr:
        rows.append(["My Qwen loop + Sonnet rerank (top 30)", f"{rr['verdicts'][0]:.3f}", "Tinker + Prime",
                     f"55M tokens + ${rr['usd']:.2f}", f"107k tokens + ${rr['usd'] / rr['n']:.3f}"])
    table(s, 0.6, 1.7, 12.1, rows, [3.7, 1.6, 1.6, 2.9, 2.3], 14)
    spent = TOTAL_PRIME
    text(s, 0.6, 5.1, 12.1, 2.2, [
        f"**My Prime spend in total: ~${spent:.0f} of $300.",
        "Synthetic ladder of 10 judges ~$71 (Opus alone $38), Sonnet labels for training $34, synthetic reranks ~$19, "
        f"real Gemma + Haiku ${J['gemma4-31b']['usd'] + J['haiku45']['usd']:.0f}"
        + (f", real rerank ${rr['usd']:.0f}." if rr else "."),
        "Opus 5.5 was left out of the real run: ~$200 for 512 queries.",
        "Best value: my Qwen needs no API calls once trained, and beats both Haiku and Gemma-31B.",
    ], 15)

    out = ROOT / "docs" / "judge_slides.pptx"
    p.save(out)
    print("->", out)


if __name__ == "__main__":
    IMG.mkdir(parents=True, exist_ok=True)
    pipeline_chart()
    ladder_chart()
    qwen_chart()
    rerank_chart()
    R = json.load(open(REAL))
    real_ladder_chart(R)
    real_arms_chart(R)
    real_errors_chart(R)
    real_rerank_chart(R)
    slides(R)
