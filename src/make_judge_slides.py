"""Four slides on parts E and D (judge ladder, Sonnet-trained Qwen, final rerank), from results/judges/*.json.

    python make_judge_slides.py      # -> docs/judge_slides.pptx, charts in docs/img/judge_*.png
"""
import json
from pathlib import Path

import matplotlib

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


def slides():
    p = Presentation()
    p.slide_width, p.slide_height = Inches(13.333), Inches(7.5)
    blank = p.slide_layouts[6]

    s = p.slides.add_slide(blank)
    title(s, "Does a better judge make better search?",
          "Parts E + D, OBLIQ Writing-Style (synthetic queries only) - Alain")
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

    out = ROOT / "docs" / "judge_slides.pptx"
    p.save(out)
    print("->", out)


if __name__ == "__main__":
    IMG.mkdir(parents=True, exist_ok=True)
    pipeline_chart()
    ladder_chart()
    qwen_chart()
    rerank_chart()
    slides()
