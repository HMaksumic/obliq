"""Every Math system on the same splits: test (101 held-out queries), all 151, and dev (50)."""
import numpy as np

from common import evaluate, load, load_qrels, ndcg
from rerank import paired
from rerank2 import grades_of, split, first_stage_of, VARIANTS
from score import probe_scores, rrf, run_of
from taxonomy import best_scores, flat, matrices

corpus, queries, ex = load()
ids = [d["_id"] for d in corpus]
qrels = load_qrels()
A = lambda t: np.load(f"../annotations/{t}.npy")
dense = np.load("../runs/qwen3-0.6b_scores.npy")
Dn, Qn, Ds, Qs = A("qwen3-8b_nosketch"), A("q_qwen3-8b_nosketch"), A("qwen3-8b_sketch"), A("q_qwen3-8b_sketch")
F = flat()
Dt, Qt, _ = matrices("qwen-top3", ids, queries, len(F))
first = rrf(probe_scores(Dn, Qn, "cos"), dense)
tie = (first - first.min()) / (first.max() - first.min()) * 1e-3
R = lambda S: run_of(S, queries, ids, ex)


def rerank(base_name, variant):
    base, G, k = first_stage_of(base_name), grades_of(variant), VARIANTS.get(variant, {}).get("k", 50)
    return {q: sorted(r[:k], key=lambda d: (-G[q].get(d, 0), r.index(d))) + r[k:] if q in G else r
            for q, r in base.items()}


systems = [
    ("BM25", R(np.load("../runs/bm25_scores.npy"))),
    ("Dense: Qwen3-Embedding-0.6B", R(dense)),
    ("Probes alone (problem only)", R(probe_scores(Dn, Qn, "cos"))),
    ("Probes + dense (problem only) [first stage]", R(first)),
    ("Probes alone (with sketches)", R(probe_scores(Ds, Qs, "cos"))),
    ("Probes + dense (with sketches)", R(rrf(probe_scores(Ds, Qs, "cos"), dense))),
    ("IDF probes + dense (with sketches)", R(rrf(probe_scores(Ds, Qs, "idf"), dense))),
    ("Taxonomy match alone", R(Qt @ Dt.T + tie)),
    ("Taxonomy + first stage (fused)", R(best_scores())),
    ("Sonnet rerank of first stage top 50", rerank("fusion", "grade")),
    ("Sonnet rerank of taxonomy top 50 (stacked)", rerank("taxonomy", "grade-tax")),
]
sp = split()
test, dev = set(sp["test"]), set(sp["dev"])
dense_run = systems[1][1]
print(f"{'system':46s} | test nDCG R@100 pool | all nDCG R@100 | vs dense (test) [95% CI]")
for name, run in systems:
    t = {q: r for q, r in run.items() if q in test}
    et, ep = evaluate(t), evaluate(t, "qrels_pool.tsv")
    have_all = all(q in run for q in qrels)
    ea = evaluate(run)
    m, lo, hi, w, l = paired(t, {q: dense_run[q] for q in t}, qrels)
    print(f"{name:46s} | {et['ndcg@10']:.3f} {et['recall@100']:.3f} {ep['ndcg@10']:.3f} | "
          f"{ea['ndcg@10']:.3f} {ea['recall@100']:.3f} | {m:+.3f} [{lo:+.3f}, {hi:+.3f}] {w}/{l}")

print("\nDev-only reranker ablations (50 dev queries)")
devrun = lambda run: evaluate({q: r for q, r in run.items() if q in dev})["ndcg@10"]
for name, base, v in [("first stage (no rerank)", "fusion", None), ("taxonomy (no rerank)", "taxonomy", None),
                      ("0-3 grader, Sonnet", "fusion", "grade"), ("0-3 grader, Opus", "fusion", "grade-opus"),
                      ("reason then 0-10", "fusion", "reason"), ("meta-program framing", "fusion", "meta"),
                      ("in-context clustering", "fusion", "group"), ("top 100, IDF first stage", "idf-sketch", "grade-idf100"),
                      ("stacked on taxonomy", "taxonomy", "grade-tax")]:
    run = first_stage_of(base) if v is None else rerank(base, v)
    print(f"  {name:28s} {devrun(run):.3f}")
