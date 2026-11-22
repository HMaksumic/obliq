"""Loss analysis for probe retrieval on Math (query-as-document, cos + dense RRF).

For each query, where do the gold docs land, and why? Each query is put in one bucket:
  win/tie/loss      fusion nDCG@10 vs. dense
  no-signal         the query fires (p>0.5) on fewer than 3 probes: bank coverage gap
  no-overlap        gold docs share almost none of the query's fired probes: annotator or bank
  crowded           gold docs share the query's probes, but so do many non-gold docs: probes too generic

    python analyze.py --tag qwen3-8b_nosketch [--examples 5]
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from common import load, load_qrels, ndcg, query_problem
from score import probe_scores, ranks, rrf, run_of

ROOT = Path(__file__).resolve().parent.parent


def main(args):
    corpus, queries, excluded = load()
    doc_ids = [d["_id"] for d in corpus]
    pos = {d: i for i, d in enumerate(doc_ids)}
    probes = json.load(open(ROOT / "probes" / "bank_k500.json"))
    D = np.load(ROOT / "annotations" / f"{args.tag}.npy")
    Q = np.load(ROOT / "annotations" / f"q_{args.tag}.npy")
    dense = np.load(ROOT / "runs" / "qwen3-0.6b_scores.npy")
    S = probe_scores(D, Q, "cos")
    F = rrf(S, dense)
    qrels = load_qrels()
    runs = {n: run_of(M, queries, doc_ids, excluded) for n, M in
            (("dense", dense), ("probes", S), ("fusion", F))}
    Rf, Rd = ranks(F), ranks(dense)
    Db, Qb = D > 0.5, Q > 0.5

    rows = []
    for i, q in enumerate(queries):
        rel = qrels.get(q["_id"])
        if not rel:
            continue
        g = [pos[d] for d in rel]
        fired = np.flatnonzero(Qb[i])
        # Share of the query's fired probes that each gold doc also fires on.
        share = Db[np.ix_(g, fired)].mean(1) if len(fired) else np.zeros(len(g))
        # How many corpus docs share at least as many fired probes as the median gold doc.
        k_gold = np.median(Db[np.ix_(g, fired)].sum(1)) if len(fired) else 0
        crowd = int((Db[:, fired].sum(1) >= max(k_gold, 1)).sum()) if len(fired) else 0
        nd = {n: ndcg(runs[n][q["_id"]], rel) for n in runs}
        if len(fired) < 3:
            why = "no-signal"
        elif np.median(share) < 0.25:
            why = "no-overlap"
        else:
            why = "crowded"
        rows.append(dict(i=i, qid=q["_id"], n_gold=len(g), n_fired=len(fired),
                         share=float(np.median(share)), crowd=crowd,
                         best_rank_f=int(Rf[i, g].min()), best_rank_d=int(Rd[i, g].min()),
                         med_rank_f=float(np.median(Rf[i, g])), why=why, **nd))

    d = np.array([r["fusion"] - r["dense"] for r in rows])
    for r, x in zip(rows, d):
        r["outcome"] = "win" if x > 1e-9 else "loss" if x < -1e-9 else "tie"
    print(f"{len(rows)} queries: " + ", ".join(f"{k} {v}" for k, v in
                                                Counter(r["outcome"] for r in rows).items()))
    zero = [r for r in rows if r["fusion"] == 0]
    print(f"fusion nDCG@10 = 0 on {len(zero)} queries; best gold rank there: median "
          f"{np.median([r['best_rank_f'] for r in zero]):.0f}")

    print("\nbucket       n   fusion  dense  fired  share  crowd  best-rank  wins/losses")
    for b in ("no-signal", "no-overlap", "crowded"):
        R = [r for r in rows if r["why"] == b]
        if not R:
            continue
        m = lambda k: np.mean([r[k] for r in R])
        md = lambda k: np.median([r[k] for r in R])
        c = Counter(r["outcome"] for r in R)
        print(f"{b:10s} {len(R):3d}   {m('fusion'):.3f}  {m('dense'):.3f}  {md('n_fired'):5.0f}  "
              f"{md('share'):.2f}  {md('crowd'):5.0f}  {md('best_rank_f'):9.0f}  {c['win']}/{c['loss']}")

    # Is the problem ranking (gold in top 100 but low) or recall (gold not found at all)?
    br = np.array([r["best_rank_f"] for r in rows])
    print(f"\nbest gold rank under fusion: top-10 {np.mean(br < 10):.0%}, 10-49 "
          f"{np.mean((br >= 10) & (br < 50)):.0%}, 50-99 {np.mean((br >= 50) & (br < 100)):.0%}, "
          f">=100 {np.mean(br >= 100):.0%}")
    allg = np.concatenate([Rf[r["i"], [pos[x] for x in qrels[r["qid"]]]] for r in rows])
    for k in (10, 20, 50, 100):
        print(f"  gold docs in fusion top-{k}: {np.mean(allg < k):.1%}")
    # nDCG@10 if the top-k were reordered perfectly (upper bound for a top-k reranker).
    for k in (20, 50, 100):
        ub = np.mean([ndcg([x for x in runs["fusion"][r["qid"]][:k] if x in qrels[r["qid"]]],
                           qrels[r["qid"]]) for r in rows])
        print(f"  perfect rerank of top-{k}: nDCG@10 {ub:.3f}")

    # Probe frequency: generic probes (fire on many docs) vs. dead ones (never fire).
    rate = Db.mean(0)
    print(f"\nprobe yes-rate: dead (<0.1%) {np.sum(rate < 1e-3)}, rare (<1%) {np.sum(rate < 1e-2)}, "
          f"generic (>20%) {np.sum(rate > 0.2)}")
    for j in np.argsort(-rate)[:5]:
        print(f"  {rate[j]:.0%}  {probes[j]}")

    json.dump(rows, open(ROOT / "runs" / f"analysis_{args.tag}.json", "w"), indent=1)

    texts = {x["_id"]: x["text"] for x in corpus}
    losses = sorted([r for r in rows if r["outcome"] == "loss"], key=lambda r: r["fusion"] - r["dense"])
    for r in losses[: args.examples]:
        i = r["i"]
        print("\n" + "=" * 100)
        print(f"{r['qid']}  dense {r['dense']:.3f} -> fusion {r['fusion']:.3f}  [{r['why']}]  "
              f"gold {r['n_gold']}, best gold rank fusion {r['best_rank_f']} / dense {r['best_rank_d']}")
        print("QUERY:", query_problem(queries[i]["text"])[:500].replace("\n", " "))
        print("query fires:", *[f"\n  {Q[i, j]:.2f} {probes[j]}" for j in np.argsort(-Q[i])[:5]])
        g = sorted(qrels[r["qid"]], key=lambda x: Rf[i, pos[x]])[0]
        print(f"\nBEST GOLD (fusion rank {Rf[i, pos[g]]}):", texts[g][:300].replace("\n", " "))
        print("gold fires:", *[f"\n  {D[pos[g], j]:.2f} {probes[j]}" for j in np.argsort(-D[pos[g]])[:5]])
        top = runs["fusion"][r["qid"]][0]
        print("\nFUSION TOP-1 (non-gold):", texts[top][:300].replace("\n", " "))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="qwen3-8b_nosketch")
    ap.add_argument("--examples", type=int, default=4)
    main(ap.parse_args())
