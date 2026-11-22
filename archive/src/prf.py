"""Pseudo-relevance feedback from judge grades: the candidates the judge rates highly are used
as extra queries over the whole corpus (probe vectors and dense embeddings), then fused.

    python prf.py --variant grade --split dev
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import evaluate, load
from rerank2 import grades_of, split
from score import normalize, probe_scores, rrf, run_of

ROOT = Path(__file__).resolve().parent.parent


def prf_scores(grades, queries, doc_ids, D, Q, E, QE, min_grade, top):
    """Return (probe, dense) score matrices with the query replaced by query + judged-relevant docs."""
    pos = {d: i for i, d in enumerate(doc_ids)}
    Qp, Qe = Q.copy(), QE.copy()
    for i, q in enumerate(queries):
        g = grades.get(q["_id"])
        if not g:
            continue
        J = [pos[d] for d, s in sorted(g.items(), key=lambda x: -x[1]) if s >= min_grade][:top]
        if J:
            Qp[i] = normalize(Q[i:i + 1])[0] + normalize(D[J]).mean(0)
            Qe[i] = normalize(QE[i:i + 1])[0] + normalize(E[J]).mean(0)
    return probe_scores(D, Qp, "cos"), normalize(Qe) @ normalize(E).T


def main(a):
    corpus, queries, excluded = load()
    doc_ids = [d["_id"] for d in corpus]
    D = np.load(ROOT / "annotations/qwen3-8b_nosketch.npy")
    Q = np.load(ROOT / "annotations/q_qwen3-8b_nosketch.npy")
    E, QE = np.load(ROOT / "runs/qwen3_doc_emb.npy"), np.load(ROOT / "runs/qwen3_query_emb.npy")
    qids = set(split()[a.split])
    grades = {q: g for q, g in grades_of(a.variant).items() if q in qids}
    sub = lambda run: {q: r for q, r in run.items() if q in qids}
    base = rrf(probe_scores(D, Q, "cos"), normalize(QE) @ normalize(E).T)
    print(f"first stage {evaluate(sub(run_of(base, queries, doc_ids, excluded)))['ndcg@10']:.3f}")
    from rerank import reranked
    rr = reranked(run_of(base, queries, doc_ids, excluded), grades)
    print(f"rerank only {evaluate(sub(rr))['ndcg@10']:.3f}")
    for mg in a.min_grade:
        for top in (3, 5, 10):
            P, De = prf_scores(grades, queries, doc_ids, D, Q, E, QE, mg, top)
            F = rrf(P, De)
            r1 = run_of(F, queries, doc_ids, excluded)
            # Judged-relevant candidates stay on top; PRF orders everything else.
            r2 = {}
            for q, ids in r1.items():
                g = grades.get(q, {})
                hi = sorted([d for d in g if g[d] >= mg], key=lambda d: -g[d])
                r2[q] = hi + [d for d in ids if d not in hi][: 100 - len(hi)]
            e1, e2 = evaluate(sub(r1)), evaluate(sub(r2))
            print(f"min grade {mg} top {top:2d}: PRF {e1['ndcg@10']:.3f} R@100 {e1['recall@100']:.3f} | "
                  f"judged-first + PRF {e2['ndcg@10']:.3f} R@100 {e2['recall@100']:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="grade")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--min-grade", type=int, nargs="+", default=[2, 3])
    main(ap.parse_args())
