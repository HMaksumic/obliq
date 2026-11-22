"""One-time evaluation of the frozen systems on the real (test-only) queries, next to the baselines.

    OBLIQ_TASK=math    python final_eval.py
    OBLIQ_TASK=twitter python final_eval.py
"""
from pathlib import Path

import numpy as np

import qwen_rerank as qr
from common import TASK, evaluate, load
from score import run_of

ROOT = Path(__file__).resolve().parent.parent
runs = ROOT / "runs" / ("" if TASK == "math" else TASK)
corpus, queries, ex = load()
ids = [d["_id"] for d in corpus]


def show(name, run):
    e = evaluate(run)
    pooled = ""
    if (ROOT / "data" / TASK / "qrels_pool.tsv").exists():
        pooled = f"  | pooled nDCG@10 {evaluate(run, 'qrels_pool.tsv')['ndcg@10']:.3f}"
    print(f"{name:52s} | nDCG@10 {e['ndcg@10']:.3f}  R@100 {e['recall@100']:.3f}{pooled}", flush=True)


print(f"{TASK}, n={len(queries)} real queries")
show("BM25", run_of(np.load(runs / "bm25_scores.npy"), queries, ids, ex))
show("Dense Qwen3-Embedding-0.6B", run_of(np.load(runs / "qwen3-0.6b_scores.npy"), queries, ids, ex))
if (runs / "qwen3-8b-emb_scores.npy").exists():
    show("Dense Qwen3-Embedding-8B", run_of(np.load(runs / "qwen3-8b-emb_scores.npy"), queries, ids, ex))
base = qr.first_stage()
show("First stage (frozen)", base)
v = "sketch" if qr.IS_MATH else "plain"
P = qr.merged(v)
assert len(P) == len(base), (len(P), len(base))
K = qr.K
by_p = {q: sorted(r[:K], key=lambda d: -P[q][d]) + r[K:] for q, r in base.items()}
fused = {}
for q, r in base.items():
    pr = {d: i for i, d in enumerate(sorted(r[:K], key=lambda d: -P[q][d]))}
    fused[q] = sorted(r[:K], key=lambda d: -(1 / (60 + pr[d]) + 1 / (60 + r.index(d)))) + r[K:]
frozen = "p(yes)" if qr.IS_MATH else "RRF"
show(f"+ Qwen3-8B rerank ({v}), by p(yes)" + ("  [FROZEN]" if frozen == "p(yes)" else ""), by_p)
show(f"+ Qwen3-8B rerank ({v}), RRF with first" + ("  [FROZEN]" if frozen == "RRF" else ""), fused)
