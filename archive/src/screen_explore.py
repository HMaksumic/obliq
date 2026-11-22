"""Compare screening variants on synthetic Twitter by recall of implicit positives (qrels_impl.tsv).

    OBLIQ_TASK=twitter_synth2 python screen_explore.py
Qwen source: plain or implicit-aware screening of the hyde top 1000. Haiku bit: index-time implicit
label per tweet, used as an extra RRF list (implicit tweets first) or a rank penalty on explicit ones.
"""
import json
from pathlib import Path

import numpy as np

import synth_eval as se
from common import evaluate, load, load_qrels, rank
from score import rrf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "rerank"
RUNS = ROOT / "runs" / "twitter_synth2"
corpus, queries, ex = load()
ids = [d["_id"] for d in corpus]
qi = load_qrels("qrels_impl.tsv")
BIT = {r["_id"]: r["implicit"] for r in map(json.loads, open(ROOT / "taxonomy_twitter" / "implicit_haiku.jsonl"))}
S = rrf(np.load(RUNS / "gloss_scores.npy"), np.load(RUNS / "qwen3-0.6b_scores.npy"), np.load(RUNS / "hyde_sonnet_scores.npy"))
top = {q["_id"]: rank(S[i], ids, ex.get(q["_id"], []), k=1000) for i, q in enumerate(queries)}


def qwen(variant):
    P = {}
    for f in OUT.glob(f"qwen_twitter_synth2_{variant}_k1000_hyde_s*of*.json"):
        P.update(json.load(open(f)))
    return P


def order(lists, c=60):
    """RRF over several orderings of each query's top 1000. lists: functions r -> ordered list."""
    out = {}
    for q, r in top.items():
        pos = [{d: j for j, d in enumerate(f(q, r))} for f in lists]
        out[q] = sorted(r, key=lambda d: -sum(1 / (c + p[d]) for p in pos))
    return out


first = lambda q, r: r
by = lambda P: (lambda q, r: sorted(r, key=lambda d: -P[q][d]))
bitfirst = lambda q, r: sorted(r, key=lambda d: not BIT.get(d, True))  # implicit first, stable


def penal(run, n):
    """Push explicit tweets down n ranks."""
    out = {}
    for q, r in run.items():
        out[q] = [d for _, d in sorted(((j + (0 if BIT.get(d, True) else n), d) for j, d in enumerate(r)))]
    return out


def report(name, run):
    ks = (10, 50, 100)
    rec = "  ".join(f"{np.mean([len(set(run[q][:k]) & set(r)) / len(r) for q, r in qi.items()]):.3f}" for k in ks)
    print(f"{name:44s} impl nDCG {evaluate(run, 'qrels_impl.tsv')['ndcg@10']:.3f} | impl R@10/50/100 {rec}", flush=True)


Pp, Pi = qwen("plain"), qwen("implicit")
report("first stage (hyde)", top)
report("screen: rrf(qwen plain, first) [current]", order([first, by(Pp)]))
report("screen: rrf(qwen implicit, first)", order([first, by(Pi)]))
report("screen: rrf(qwen plain, qwen implicit, first)", order([first, by(Pp), by(Pi)]))
for name, base in [("plain", order([first, by(Pp)])), ("implicit", order([first, by(Pi)]))]:
    report(f"screen {name} + bit as RRF list", order([first, by(Pp if name == 'plain' else Pi), bitfirst]))
    for n in (25, 50, 100):
        report(f"screen {name} + explicit pushed down {n}", penal(base, n))
