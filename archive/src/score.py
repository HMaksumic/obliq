"""Checklist items 4-5 for Math, query-as-document variant.

Each query's problem is annotated with the same probes as the corpus, so retrieval compares
probe vectors directly (no mapper call). Variants differ in how probes are weighted, then
each is fused with the Qwen3-Embedding ranking by reciprocal-rank fusion (no tuning).

    python score.py --doc-ann annotations/X.npy --query-ann annotations/Y.npy
"""
import argparse
from pathlib import Path

import numpy as np

from common import evaluate, load, rank

ROOT = Path(__file__).resolve().parent.parent


def normalize(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def probe_scores(D, Q, mode):
    if mode == "hard":
        D, Q = (D > 0.5).astype(np.float32), (Q > 0.5).astype(np.float32)
    if mode in ("cos", "hard"):
        return normalize(Q) @ normalize(D).T
    if mode == "idf":
        # A "yes" on a rare probe says more than one on a probe most problems satisfy.
        w = -np.log(D.mean(0) + 1e-3)
        return normalize(Q * w) @ normalize(D * w).T
    if mode == "z":
        mu, sd = D.mean(0), D.std(0) + 1e-3
        return normalize((Q - mu) / sd) @ normalize((D - mu) / sd).T
    raise ValueError(mode)


def ranks(S):
    """Per-query rank of every doc (0 = best)."""
    return (-S).argsort(1).argsort(1)


def rrf(*Ss, k=60):
    return sum(1.0 / (k + 1 + ranks(S)) for S in Ss)


def run_of(S, queries, doc_ids, excluded):
    return {q["_id"]: rank(S[i], doc_ids, excluded.get(q["_id"], [])) for i, q in enumerate(queries)}


def main(args):
    corpus, queries, excluded = load()
    doc_ids = [d["_id"] for d in corpus]
    D, Q = np.load(ROOT / args.doc_ann), np.load(ROOT / args.query_ann)
    assert D.shape == (len(corpus), Q.shape[1]) and len(Q) == len(queries), (D.shape, Q.shape)
    assert not np.isnan(D).any() and not np.isnan(Q).any()
    dense = np.load(ROOT / "runs" / "qwen3-0.6b_scores.npy")

    rows = [("qwen3-0.6b (dense)", dense)]
    for mode in ("cos", "hard", "idf", "z"):
        S = probe_scores(D, Q, mode)
        rows += [(f"probes:{mode}", S), (f"probes:{mode} + dense RRF", rrf(S, dense))]

    print(f"{'system':28s} gold nDCG@10  R@100 | pool nDCG@10  R@100")
    for name, S in rows:
        run = run_of(S, queries, doc_ids, excluded)
        g, p = evaluate(run), evaluate(run, "qrels_pool.tsv")
        print(f"{name:28s} {g['ndcg@10']:11.3f} {g['recall@100']:6.3f} | "
              f"{p['ndcg@10']:11.3f} {p['recall@100']:6.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc-ann", required=True)
    ap.add_argument("--query-ann", required=True)
    main(ap.parse_args())
