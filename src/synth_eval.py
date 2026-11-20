"""Evaluate systems on the synthetic tuning queries (never the real ones).

    OBLIQ_TASK=math_synth    python synth_eval.py math
    OBLIQ_TASK=twitter_synth python synth_eval.py twitter

Math: one positive per query (the seed problem). Twitter: pooled positives (seed + Sonnet-judged
pool from dense-on-description, seed neighbors and BM25-on-seed), so dense-on-description is
favored by construction; the seed-only columns carry no such bias.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

from common import TASK, evaluate, load, load_qrels
from score import probe_scores, rrf, run_of

ROOT = Path(__file__).resolve().parent.parent
corpus, queries, ex = load()
ids = [d["_id"] for d in corpus]
qrels = load_qrels()
seed = {}
if TASK.startswith("twitter_synth"):
    seed = {r["qid"]: r["seed"] for r in map(json.loads, open(ROOT / "data" / TASK / "judged.jsonl"))}
elif TASK == "math_synth":
    seed = {q: next(iter(r)) for q, r in qrels.items()}
R = lambda S: run_of(S, queries, ids, ex)
runs_dir = ROOT / "runs" / TASK
A = lambda t: np.load(ROOT / "annotations" / f"{t}.npy")
norm_tie = lambda S: (S - S.min()) / (S.max() - S.min()) * 1e-3


def seed_metrics(run):
    rr, r10, r100 = [], [], []
    for q, s in seed.items():
        r = run[q]
        k = r.index(s) + 1 if s in r else 10 ** 9
        rr.append(1 / k if k <= 1000 else 0)
        r10.append(k <= 10)
        r100.append(k <= 100)
    return np.mean(rr), np.mean(r10), np.mean(r100)


def report(systems):
    print(f"{'system':44s} | nDCG@10  R@100 | seed MRR  R@10  R@100   (n={len(queries)})")
    for name, S in systems:
        run = R(S)
        e = evaluate(run)
        m, a, b = seed_metrics(run)
        print(f"{name:44s} | {e['ndcg@10']:7.3f} {e['recall@100']:6.3f} | {m:8.3f} {a:5.3f} {b:6.3f}", flush=True)


def math():
    import taxonomy
    from taxonomy import flat, top3
    F = flat()
    fam = np.array([fi for fi, *_ in F])
    to_fam = np.eye(fam.max() + 1)[fam]
    dense = np.load(runs_dir / "qwen3-0.6b_scores.npy")
    probes = probe_scores(A("qwen3-8b_nosketch"), A("q_synth_nosketch"), "cos")
    first = rrf(probes, dense)
    tie = norm_tie(first)
    Dt = top3(A("qwen3-8b_tax"))
    systems = [("BM25", np.load(runs_dir / "bm25_scores.npy")), ("Dense 0.6B", dense),
               ("Probes alone (problem only)", probes), ("Probes + dense [first stage]", first)]
    if (ROOT / "annotations" / "q_synth_sketch_qsk.npy").exists():
        ps = probe_scores(A("qwen3-8b_sketch"), A("q_synth_sketch_qsk"), "cos")
        systems += [("Probes + dense, Qwen query sketch", rrf(ps, dense))]
    for label, tag in [("problem only", "q_synth_tax_nosk"), ("Qwen sketch", "q_synth_tax_qsk")]:
        if not (ROOT / "annotations" / f"{tag}.npy").exists():
            continue
        P = A(tag)
        Q = top3(P)
        mp, fm = Q @ Dt.T + tie, (Q @ to_fam) @ (Dt @ to_fam).T + tie
        systems += [(f"Taxonomy alone ({label})", mp),
                    (f"Taxonomy + family ({label})", rrf(mp, fm)),
                    (f"Taxonomy + first stage ({label})", rrf(mp, first)),
                    (f"Taxonomy + family + first [chosen] ({label})", rrf(mp, fm, first))]
    report(systems)


def twitter():
    import tw_taxonomy
    dense = np.load(runs_dir / "qwen3-0.6b_scores.npy")
    systems = [("BM25", np.load(runs_dir / "bm25_scores.npy")), ("Dense on tweets", dense)]
    for g in ("gloss", "gloss_sym"):
        p = runs_dir / f"{g}_scores.npy"
        if p.exists():
            G = np.load(p)
            systems += [(f"Dense on glosses ({g})", G), (f"Glosses + tweets ({g})", rrf(G, dense))]
    if (ROOT / "taxonomy_twitter" / f"labels_queries_{TASK}.npy").exists():
        systems += [("Stance + dense on tweets", tw_taxonomy.scores(weights=(1, 0, 1)))]
        p = runs_dir / "gloss_scores.npy"
        if p.exists():
            G = np.load(p)
            D, Q = tw_taxonomy.np.load(tw_taxonomy.OUT / "labels_corpus.npy"), np.load(
                tw_taxonomy.OUT / f"labels_queries_{TASK}.npy")
            D[:, -1] = Q[:, -1] = 0
            systems += [("Stance + glosses", rrf(Q @ D.T + norm_tie(G), G)),
                        ("Stance + glosses + tweets", rrf(Q @ D.T + norm_tie(G), G, dense))]
    report(systems)


if __name__ == "__main__":
    {"math": math, "twitter": twitter}[sys.argv[1]]()
