"""Does a 13x larger dense model close the gap? 8B embedding alone and swapped into our fusions (test split)."""
import numpy as np

from common import evaluate, load, load_qrels
from rerank import paired
from rerank2 import split
from score import probe_scores, rrf, run_of
from taxonomy import best_scores

corpus, queries, ex = load()
ids = [d["_id"] for d in corpus]
qrels = load_qrels()
A = lambda t: np.load(f"../annotations/{t}.npy")
d06, d8 = np.load("../runs/qwen3-0.6b_scores.npy"), np.load("../runs/qwen3-8b-emb_scores.npy")
P = probe_scores(A("qwen3-8b_nosketch"), A("q_qwen3-8b_nosketch"), "cos")
R = lambda S: run_of(S, queries, ids, ex)
systems = [
    ("Dense 0.6B", R(d06)),
    ("Dense 8B", R(d8)),
    ("Probes + dense 0.6B", R(rrf(P, d06))),
    ("Probes + dense 8B", R(rrf(P, d8))),
    ("Taxonomy fused (0.6B)", R(best_scores())),
    ("Taxonomy fused (8B)", R(best_scores("qwen3-8b-emb"))),
]
test = set(split()["test"])
T = lambda run: {q: r for q, r in run.items() if q in test}
ref = T(systems[1][1])
print(f"{'system':24s} | test nDCG R@100 pool | all nDCG R@100 | vs dense 8B (test) [95% CI]")
for name, run in systems:
    t = T(run)
    et, ep, ea = evaluate(t), evaluate(t, "qrels_pool.tsv"), evaluate(run)
    m, lo, hi, w, l = paired(t, ref, qrels)
    print(f"{name:24s} | {et['ndcg@10']:.3f} {et['recall@100']:.3f} {ep['ndcg@10']:.3f} | "
          f"{ea['ndcg@10']:.3f} {ea['recall@100']:.3f} | {m:+.3f} [{lo:+.3f}, {hi:+.3f}] {w}/{l}")
