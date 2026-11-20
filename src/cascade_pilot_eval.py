"""Pilot evaluation for one cascade stage on a query subset: gold recall at depth before and after the stage.

    OBLIQ_TASK=congress_synthq python cascade_pilot_eval.py --stage 1 --qids ../data/congress_synthq/hard_qids.json
"""
import argparse
import json

import numpy as np

import cascade as C
from common import load, load_qrels, rank


def main(a):
    corpus, queries, ex = load()
    ids = [d["_id"] for d in corpus]
    qr = load_qrels()
    S = C.first_scores()
    keep = set(json.load(open(a.qids)))
    P = C.scores(a.stage)
    qs = [(i, q["_id"]) for i, q in enumerate(queries) if q["_id"] in keep and q["_id"] in P]
    n = C.STAGES[a.stage][1]
    before, by_p, fused = [], [], []
    for i, q in qs:
        r = rank(S[i], ids, ex.get(q, []), k=C.DEPTH0)
        g = next(iter(qr[q]))
        top = r[:n]
        pq = P[q]
        p_order = sorted(top, key=lambda d: -pq[d])
        pr = {d: j for j, d in enumerate(p_order)}
        f_order = sorted(top, key=lambda d: -(1 / (61 + pr[d]) + 1 / (61 + top.index(d))))
        for lst, order in ((before, r), (by_p, p_order + r[n:]), (fused, f_order + r[n:])):
            lst.append(order.index(g) + 1 if g in order else 10 ** 6)
    print(f"stage {a.stage} ({C.STAGES[a.stage][0]}, reads top {n}) on {len(qs)} queries")
    print(f"{'ordering':28s} " + " ".join(f"R@{k:<5}" for k in (10, 100, 300, 1000, 2000, n)) + "  median gold rank")
    for name, rk in (("before (first stage)", before), ("p(yes) alone", by_p), ("RRF(first, p(yes))", fused)):
        rk = np.array(rk)
        print(f"{name:28s} " + " ".join(f"{np.mean(rk <= k):.3f} " for k in (10, 100, 300, 1000, 2000, n))
              + f"  {int(np.median(rk))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--qids", required=True)
    main(ap.parse_args())
