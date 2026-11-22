"""One-time evaluation of the frozen big-model systems on the real (test-only) queries.

    OBLIQ_TASK=math    python final_big_eval.py
    OBLIQ_TASK=twitter python final_big_eval.py
$/query is online (non-batch) API price for query-time calls only; index-time work is excluded.
Query-side extras measured on the synthetic sets: Sonnet example tweets $0.0047, Sonnet query sketch $0.0098.
"""
import json
from pathlib import Path

import numpy as np

from common import TASK, evaluate, load
from score import run_of

ROOT = Path(__file__).resolve().parent.parent
corpus, queries, ex = load()
ids = [d["_id"] for d in corpus]
runs = ROOT / "runs" / ("" if TASK == "math" else TASK)
PRICE = {"sonnet": (2e-6, 10e-6), "haiku": (1e-6, 5e-6)}
POOL = (ROOT / "data" / TASK / "qrels_pool.tsv").exists()
PAPER = {"math": [("Gemini-Embedding-2", .144, .147), ("GPT-5.2 query rewriter", .142, .185),
                  ("GPT-5.2 multi-hop agent", .161, .207), ("Oracle GPT-5.2 tournament", .279, .329)],
         "twitter": [("Gemini-Embedding-2", .068, .132), ("GPT-5.2 query rewriter", .066, .139),
                     ("GPT-5.2 multi-hop agent", .141, .215), ("Oracle GPT-5.2 tournament", .331, .436)]}[TASK]


def show(name, run, cost=""):
    e = evaluate(run)
    p = f"{evaluate(run, 'qrels_pool.tsv')['ndcg@10']:7.3f}" if POOL else "      -"
    print(f"{name:52s} | {e['ndcg@10']:7.3f} {p} {e['recall@100']:6.3f} | {cost}", flush=True)


def cost_of(rows, model, extra):
    pi, po = PRICE[model]
    return f"{extra + np.mean([u[0] * pi + u[1] * po for u in (r['usage'] for r in rows)]):.4f}"


print(f"{TASK}, n={len(queries)} real queries")
print(f"{'system':52s} | nDCG@10  pooled  R@100 | $/query")
show("BM25", run_of(np.load(runs / "bm25_scores.npy"), queries, ids, ex))
show("Dense Qwen3-Embedding-0.6B", run_of(np.load(runs / "qwen3-0.6b_scores.npy"), queries, ids, ex))
for name, g, p in PAPER:
    print(f"{'[paper] ' + name:52s} | {g:7.3f} {p:7.3f}      - |")
if TASK == "math":
    import math_big as mb
    show("Ours, no API: probes + dense", mb.first_stage("probes"), "0")
    base = mb.first_stage("all")
    show("Ours: Sonnet sketch + taxonomy/probes first stage", base, "0.0098")
    for model in ("sonnet", "haiku"):
        f = mb.OUT / f"mgrades_math_all_k50_{model}.jsonl"
        if f.exists():
            rows = list(map(json.loads, open(f)))
            assert len(rows) == len(base), (len(rows), len(base))
            show(f"  + {model} rerank top 50" + ("  [FROZEN]" if model == "sonnet" else ""),
                 mb.reranked(base, {r["qid"]: r["grades"] for r in rows}, 50), cost_of(rows, model, .0098))
else:
    import tw_rerank as tr
    show("Ours, no API: descriptions + tweets", tr.first_stage("gloss"), "0")
    base = tr.first_stage("hyde")
    show("Ours: + Sonnet example tweets", base, "0.0047")
    for model in ("haiku", "sonnet"):
        f = tr.path("hyde", 100, f"claude-{model}")
        if f.exists():
            rows = list(map(json.loads, open(f)))
            assert len(rows) == len(base), (len(rows), len(base))
            show(f"  + {model} rerank top 100  [FROZEN]", tr.reranked(base, {r["qid"]: r["grades"] for r in rows}, 100),
                 cost_of(rows, model, .0047))
    f = tr.path("screen", 100, "claude-sonnet")
    if f.exists():
        base = tr.first_stage("screen")
        show("Ours: + Qwen3-8B screens top 1000 (local)", base, "0.0047")
        rows = list(map(json.loads, open(f)))
        assert len(rows) == len(base), (len(rows), len(base))
        show("  + sonnet rerank top 100  [FROZEN, screened]", tr.reranked(base, {r["qid"]: r["grades"] for r in rows}, 100),
             cost_of(rows, "sonnet", .0047))
        f = tr.path("screen", 100, "claude-sonnet", "implicit")
        if f.exists():
            rows = list(map(json.loads, open(f)))
            assert len(rows) == len(base), (len(rows), len(base))
            run1 = tr.reranked(base, {r["qid"]: r["grades"] for r in rows}, 100)
            show("  + sonnet rerank top 100, implicit prompt  [FROZEN]", run1, cost_of(rows, "sonnet", .0047))
            f2 = tr.pass2_path("claude-opus-5-5", 30)
            if f2.exists():
                rows2 = list(map(json.loads, open(f2)))
                assert len({r["qid"] for r in rows2}) == len(base), len(rows2)
                c1 = float(cost_of(rows, "sonnet", .0047))
                c2 = np.mean([u[0] * 4e-6 + u[1] * 20e-6 for u in (r["usage"] for r in rows2)])
                show("    + opus orders top 30  [FROZEN, final]", tr.with_pass2(run1, rows2), f"{c1 + c2:.4f}")
    print(f"{'[OBLIQ-IR paper, per user]':52s} |   0.177       -      - |")
