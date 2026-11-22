"""Free reranking variants on synthetic Twitter: reorder the screened top 100 using grades and
signals we already have. Scored on implicit-only labels (qrels_impl.tsv).

    OBLIQ_TASK=twitter_synth2 python rerank_explore.py
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

import tw_rerank as tr
from common import evaluate

ROOT = Path(__file__).resolve().parent.parent
BIT = {r["_id"]: r["implicit"] for r in map(json.loads, open(ROOT / "taxonomy_twitter" / "implicit_haiku.jsonl"))}
judged = {}
for f in ("judged.jsonl", "topup.jsonl"):
    for r in map(json.loads, open(ROOT / "data" / "twitter_synth2" / f)):
        judged.setdefault(r["qid"], set()).update(r["grades"])
        if "seed" in r:
            judged[r["qid"]].add(r["seed"])


def qwen(v):
    P = {}
    for f in tr.OUT.glob(f"qwen_twitter_synth2_{v}_k1000_hyde_s*of*.json"):
        P.update(json.load(open(f)))
    return P


base = tr.first_stage("screen")
Gi = tr.grades("screen", 100, "claude-sonnet-5-5", "implicit")
Gs = tr.grades("screen", 100, "claude-sonnet-5-5")
Pi, Pp = qwen("implicit"), qwen("plain")
dist = Counter(v for g in Gi.values() for v in g.values())
print("implicit-prompt grade distribution over top 100s:", dict(sorted(dist.items())),
      f"-> mean {np.mean([sum(v == 3 for v in g.values()) for g in Gi.values()]):.1f} grade-3 tweets per query")


def by(key):
    return {q: sorted(r[:100], key=lambda d: key(q, d, r)) + r[100:] for q, r in base.items()}


def report(name, run):
    un = np.mean([sum(d not in judged[q] for d in r[:10]) for q, r in run.items()])
    e = evaluate(run, "qrels_impl.tsv")
    print(f"{name:52s} impl nDCG@10 {e['ndcg@10']:.3f} | unjudged in top10 {un:.2f}", flush=True)


report("implicit grade, then screened rank [current best]", by(lambda q, d, r: (-Gi[q][d], r.index(d))))
report("implicit grade, then std grade", by(lambda q, d, r: (-Gi[q][d], -Gs[q][d], r.index(d))))
report("implicit grade, then Haiku bit", by(lambda q, d, r: (-Gi[q][d], not BIT.get(d, True), r.index(d))))
report("implicit grade, then Qwen implicit p(yes)", by(lambda q, d, r: (-Gi[q][d], -Pi[q][d])))
report("implicit grade, then Qwen plain p(yes)", by(lambda q, d, r: (-Gi[q][d], -Pp[q][d])))
report("implicit grade, then bit, then Qwen implicit", by(lambda q, d, r: (-Gi[q][d], not BIT.get(d, True), -Pi[q][d])))
report("implicit + std grades summed", by(lambda q, d, r: (-(Gi[q][d] + Gs[q][d]), r.index(d))))
report("implicit grade + 0.5 std", by(lambda q, d, r: (-(Gi[q][d] + .5 * Gs[q][d]), r.index(d))))
report("implicit grade + 0.5 bit", by(lambda q, d, r: (-(Gi[q][d] + .5 * BIT.get(d, True)), r.index(d))))
