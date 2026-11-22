"""Pooling-bias check for the Twitter synthetic set (run after qac_sim.py).

synth_twitter.py pooled each query's candidates partly from the seed tweet's 30 nearest neighbours in
Qwen3-Embedding space, and gold = seed + candidates Sonnet graded 2. A loop that expands around found
positives in that same space could be rewarded for how gold was pooled rather than for relevance.
This splits each method's found gold (eval split) into inside / outside the seed's 30-NN, using the
same rule as the pool (top 31 by cosine to the seed, minus the seed).

    OBLIQ_TASK=twitter_synth2 python qac_poolbias.py --qrels qrels_impl.tsv
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import DATA, TASK, load, load_qrels

ROOT = Path(__file__).resolve().parent.parent


def main(a):
    corpus, _, _ = load()
    pos = {d["_id"]: i for i, d in enumerate(corpus)}
    X = np.load(ROOT / "runs" / TASK / "qwen3_doc_emb.npy")
    seed = {}
    for line in open(DATA / "qrels.tsv").read().splitlines()[1:]:  # synth_twitter.judge writes the seed first
        q, d, _ = line.split("\t")
        seed.setdefault(q, d)
    gold = {q: {d for d, s in r.items() if s > 0} for q, r in load_qrels(a.qrels).items()}
    res = json.load(open(ROOT / "runs" / TASK / "qac_sim_qwen3.json"))
    hood = {}
    for q in next(iter(res["eval_verified"].values())):
        s = pos[seed[q]]
        nn = [int(i) for i in np.argsort(-(X @ X[s]))[:31] if i != s][:30]
        hood[q] = {corpus[i]["_id"] for i in nn} | {seed[q]}
    n_gold = sum(len(gold[q]) for q in hood)
    n_in = sum(len(gold[q] & hood[q]) for q in hood)
    print(f"{TASK}, eval split ({len(hood)} queries): {n_in} of {n_gold} gold ({n_in / n_gold:.0%}) lie in the "
          f"seed's 30-NN + seed (31 of {len(pos)} tweets per query)\n")
    print(f"   {'method':34s} {'gold found':>10s} {'inside 30-NN':>13s} {'outside':>8s}")
    for m, asked in res["eval_verified"].items():
        fi = sum(len(set(asked[q]) & gold[q] & hood[q]) for q in hood)
        fo = sum(len((set(asked[q]) & gold[q]) - hood[q]) for q in hood)
        print(f"   {m:34s} {fi + fo:10d} {fi:13d} {fo:8d}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--qrels", default="qrels_impl.tsv")
    main(ap.parse_args())
