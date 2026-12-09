"""Would robust Rocchio on AuthBench do better with multilingual-e5-large than with LUAR-MUD? Simulation, no API.

Our 200 English AuthBench queries (results/authbench.md), the frozen arms (cascade on the top 50 in 2 x 25; robust
Rocchio = feedback.CANDIDATE_B with Style-Embedding fused at 0.05), budget 50, once in LUAR-MUD space and once in
e5 space (run as on AuthBench: embed.e5_embed). Verdicts are simulated from gold, keyed by (seed, query, doc),
so both spaces see the same draws for the same document. Verifiers: perfect; "sonnet" at Sonnet's measured
AuthBench rates (misses 15%, false alarms 10%, as on the live cascade's candidates); "sonnet-fa20" with the 20%
false alarms measured on the live robust arm's candidates. Calibration: the LUAR rows are compared with the live
run (cascade S@5 0.295, robust 0.325).

    OBLIQ_TASK=authbench_en .venv-qac/bin/python experiments/authbench_e5_sim.py
"""
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "src")]  # experiments/, src/
import qac_live as L
from authbench import arms, english_queries, full_order, make_run, query_metrics, setup
from common import ROOT, runs_dir

VERIFIERS = {"perfect": (0.0, 0.0, (0,)), "sonnet": (0.15, 0.10, (0, 1, 2)), "sonnet-fa20": (0.15, 0.20, (0, 1, 2))}
KEYS = ("success@5", "ndcg@10", "mrr", "recall@100")
NB = 10000


class Sim:
    def __init__(self, gold, miss, fa, seed):
        self.gold, self.miss, self.fa, self.seed = gold, miss, fa, seed

    def judge(self, qid, query, docs, text):
        out = []
        for d in docs:
            u = np.random.default_rng([self.seed, zlib.crc32(f"{qid}|{d}".encode())]).random()
            out.append(int(u >= self.miss) if d in self.gold[qid] else int(u < self.fa))
        return out


def run_space(items, ids, X, Qe, style, qtext, text, ver):
    miss, fa, seeds = VERIFIERS[ver]
    gold = {it["qid"]: {ids[g] for g in it["gold"]} for it in items}
    ar = arms()
    L.warm(ar, X, Qe, style)
    res = {name: {k: np.zeros(len(items)) for k in KEYS} for name in ar}
    for seed in seeds:
        v = Sim(gold, miss, fa, seed)
        for i, it in enumerate(items):
            for name, (m, hp) in ar.items():
                r = make_run(m, hp, it, X, Qe, style)
                orc = L.Oracle({k: it[k] for k in ("qid", "qi", "ban")}, ids, v, qtext[it["qi"]], text, L.BUDGET)
                for t in range(len(r.schedule if m == "robust" else L.DEFAULT_SCHEDULE)):
                    docs = r.pick(t)
                    r.observe(docs, orc(docs))
                q = query_metrics(full_order(r, it), it["gold"])
                for k in KEYS:
                    res[name][k][i] += q[k] / len(seeds)
    return res


def ci(d, rng):
    b = rng.integers(0, len(d), (NB, len(d)))
    m = d[b].mean(1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    corpus, queries, ids, items, X, Qe, style, meta, text, qtext = setup()
    qs, _, _, C = english_queries()
    row = {q["query_id"]: i for i, q in enumerate(qs)}
    assert [c["candidate_id"] for c in C] == ids
    D5 = np.load(runs_dir() / "e5_doc_emb.npy")
    Q5all = np.load(runs_dir() / "e5_allen_query_emb.npy")
    Q5 = np.zeros((len(queries), D5.shape[1]), np.float32)
    for it in items:
        Q5[it["qi"]] = Q5all[row[it["qid"]]]
    spaces = {"LUAR-MUD": (X, Qe), "e5-large": (D5, Q5)}
    alone = {}
    for name, (Xs, Qs) in spaces.items():
        P = Xs / np.linalg.norm(Xs, axis=1, keepdims=True)
        Pq = Qs / np.maximum(np.linalg.norm(Qs, axis=1, keepdims=True), 1e-12)
        alone[name] = {k: np.array([query_metrics(np.argsort(-(P @ Pq[it["qi"]]), kind="stable"), it["gold"])[k]
                                    for it in items]) for k in KEYS}
    rng = np.random.default_rng(0)
    L_ = ["== AuthBench, our 200 English test queries, budget 50, simulated verdicts (no API); e5 - LUAR paired, "
          "95% CIs resample queries (200 distinct authors). Live run, LUAR: cascade S@5 0.295 nDCG@10 0.257, "
          "robust S@5 0.325 nDCG@10 0.286",
          "\n   embedding alone: " + " | ".join(
              f"{n} " + " ".join(f"{k} {alone[n][k].mean():.3f}" for k in KEYS) for n in spaces)]
    for ver in VERIFIERS:
        R = {n: run_space(items, ids, Xs, Qs, style, qtext, text, ver) for n, (Xs, Qs) in spaces.items()}
        L_.append(f"\n== verifier {ver} (miss {VERIFIERS[ver][0]:.0%}, false alarm {VERIFIERS[ver][1]:.0%})")
        for arm in ("cascade", "robust"):
            for n in spaces:
                L_.append(f"   {arm:8s} {n:9s} " + "  ".join(f"{k} {R[n][arm][k].mean():.3f}" for k in KEYS))
            for k in ("success@5", "ndcg@10", "recall@100"):
                m, lo, hi = ci(R["e5-large"][arm][k] - R["LUAR-MUD"][arm][k], rng)
                L_.append(f"      e5 - LUAR {k:10s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        print("\n".join(L_[-14:]), flush=True)
    txt = "\n".join(L_) + "\n"
    (ROOT / "results" / "authbench_e5_rocchio_sim.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
