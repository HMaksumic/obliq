"""Generic (EnrichIndex) vs attribute-targeted (ours) enrichment on Math, same query-side information.

Weights of EnrichIndex's Eq. 1 are tuned on the synthetic queries (math_synth) and then frozen for the
real ones, mirroring the paper's per-dataset tuning without touching real queries.

    python enrich_eval.py sketch-emb    # GPU: embed query sketches (both tasks) and doc sketches once
    python enrich_eval.py               # both tasks
"""
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ("purpose", "summary", "qa")
GRID = (0, 0.25, 0.5, 1, 2)


def sketch_emb():
    import torch
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cuda", model_kwargs={"torch_dtype": torch.float16})
    for task, f in (("math", "query_sketches.jsonl"), ("math_synth", "query_sketches_math_synth.jsonl")):
        qs = [json.loads(l)["_id"] for l in open(ROOT / "data" / task / "queries.jsonl")]
        sk = {r["_id"]: r["sketch"] for r in map(json.loads, open(ROOT / "sketches" / f))}
        np.save(ROOT / "enrich_generic" / f"qsketch_emb_{task}.npy",
                model.encode([sk.get(q, "") for q in qs], batch_size=32, normalize_embeddings=True))
    print("saved query-sketch embeddings (document-like text, so encoded without the query instruction)")


def scores(task):
    os.environ["OBLIQ_TASK"] = task
    runs = ROOT / "runs" / ("" if task == "math" else task)
    dense = np.load(runs / "qwen3-0.6b_scores.npy")
    F = {f: np.load(runs / f"enrich_{f}_scores.npy") for f in FIELDS}
    Qs = np.load(ROOT / "enrich_generic" / f"qsketch_emb_{task}.npy")
    Fs = {f: Qs @ np.load(ROOT / "enrich_generic" / f"doc_emb_{f}.npy").T for f in FIELDS}
    return dense, F, Fs


def evaluate_all(task, w=None, ws=None):
    import importlib

    import common
    os.environ["OBLIQ_TASK"] = task
    importlib.reload(common)
    import math_big
    import synth_eval
    importlib.reload(math_big)
    importlib.reload(synth_eval)
    from score import run_of
    corpus, queries, ex = common.load()
    ids = [d["_id"] for d in corpus]
    R = lambda S: run_of(S, queries, ids, ex)
    dense, F, Fs = scores(task)
    gen = lambda w: dense + sum(a * F[f] for a, f in zip(w, FIELDS))
    gen_sk = lambda w, ws: gen(w) + sum(a * Fs[f] for a, f in zip(ws, FIELDS))
    return common.evaluate, synth_eval, R, dense, gen, gen_sk, math_big


def tune():
    ev, se, R, dense, gen, gen_sk, _ = evaluate_all("math_synth")
    best = max(itertools.product(GRID, repeat=3), key=lambda w: ev(R(gen(w)))["ndcg@10"])
    best_sk = max(itertools.product(GRID, repeat=3), key=lambda ws: ev(R(gen_sk(best, ws)))["ndcg@10"])
    print(f"tuned on math_synth: content=1, purpose/summary/qa={best}; query-sketch vs purpose/summary/qa={best_sk}")
    return best, best_sk


def report(task, w, ws):
    ev, se, R, dense, gen, gen_sk, mb = evaluate_all(task)
    print(f"\n{task}, n={len(R(dense))}")
    print(f"{'system':58s} | nDCG@10  R@100 | seed MRR")

    def show(name, run):
        e = ev(run)
        m = f"{se.seed_metrics(run)[0]:.3f}" if se.seed else "   -"
        print(f"{name:58s} | {e['ndcg@10']:7.3f} {e['recall@100']:6.3f} | {m}", flush=True)

    show("Dense (problem text)", R(dense))
    print("-- no query-time API --")
    show("Generic enrichment (EnrichIndex), equal weights", R(gen((1, 1, 1))))
    show(f"Generic enrichment (EnrichIndex), tuned {w}", R(gen(w)))
    show("Targeted enrichment (ours): probes + dense", mb.first_stage("probes"))
    print("-- with the Sonnet query sketch ($0.01/query) --")
    show(f"Generic enrichment + query sketch, tuned {ws}", R(gen_sk(w, ws)))
    show("Targeted enrichment (ours): taxonomy + sketch probes + probes + dense", mb.first_stage("all"))


if __name__ == "__main__":
    if sys.argv[1:] == ["sketch-emb"]:
        sketch_emb()
    else:
        w, ws = tune()
        for t in ("math_synth", "math"):
            report(t, w, ws)
