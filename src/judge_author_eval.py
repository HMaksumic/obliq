"""Same-author judges on the cascade's candidates: Sonnet's cached verdicts vs Qwen judges' p(yes), by source.

Inputs: judge_author/pairs_<split>.jsonl (LUAR top 50 per query, gold labels, source), Qwen scores
judge_author/scores_<tag>.jsonl from judge_tinker.py --task author score, and optionally the Sonnet verdict
cache of the feedback-loop run (runs/authbench_en/verdicts.jsonl, written by authbench.py run). The cascade arm
asks Sonnet about exactly the LUAR top 50 (authbench.checks asserts it), so every test pair has a verdict.

Per judge and group of queries (all, anonymous = not arxiv, arxiv, each source):
  - cascade nDCG@10: the top 50 reordered by the judge, the rest in LUAR order. Sonnet: its "yes" documents
    first, each block in LUAR order (authbench's cascade arm). Qwen: sorted by p(yes).
  - Sonnet: miss rate (gold judged "no"), false-alarm rate (non-gold judged "yes"), precision.
  - Qwen: AUC over the candidates, and its miss rate at the threshold that gives Sonnet's false-alarm rate
    (a matched operating point; p(yes) and a yes/no verdict cannot be compared directly otherwise).
Confidence intervals: 95%, bootstrap over queries (2,000 resamples), paired for differences.

    python judge_author_eval.py --split test --qwen base8b_test --sonnet ../runs/authbench_en/verdicts.jsonl
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
J = ROOT / "judge_author"


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def ndcg10(order, gold):
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(order[:10]) if d in gold)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(10, len(gold))))
    return dcg / idcg if idcg else 0.0


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def main(a):
    rows = jl(J / f"pairs_{a.split}.jsonl")
    Q = defaultdict(list)
    for r in rows:
        Q[r["qid"]].append(r)  # file order = LUAR rank order
    for q in Q:
        Q[q].sort(key=lambda r: r["rank"])
    src = {q: v[0]["source"] for q, v in Q.items()}
    gold = {q: {r["doc_id"] for r in v if r["label"]} for q, v in Q.items()}
    gold_total = json.load(open(J / f"gold_{a.split}.json")) if (J / f"gold_{a.split}.json").exists() else None

    judges = {}
    if a.sonnet:
        cache = {(r["qid"], d): bool(y) for r in jl(Path(a.sonnet)) for d, y in zip(r["docs"], r["verdicts"])}
        missing = sum((r["qid"], r["doc_id"]) not in cache for r in rows)
        assert not missing, f"{missing} test pairs have no Sonnet verdict"
        judges["Sonnet 5.5"] = {(r["qid"], r["doc_id"]): float(cache[(r["qid"], r["doc_id"])]) for r in rows}
    for tag in a.qwen:
        S = {(r["qid"], r["doc_id"]): r["p_yes"] for r in jl(J / f"scores_{tag}.jsonl")}
        missing = sum((r["qid"], r["doc_id"]) not in S for r in rows)
        assert not missing, f"{tag}: {missing} pairs unscored"
        judges[tag] = S

    def order(name, q):
        S, v = judges[name], Q[q]
        if name.startswith("Sonnet"):
            return [r["doc_id"] for r in v if S[(q, r["doc_id"])]] + [r["doc_id"] for r in v if not S[(q, r["doc_id"])]]
        return [r["doc_id"] for r in sorted(v, key=lambda r: -S[(q, r["doc_id"])])]

    per_q = {n: {q: ndcg10(order(n, q), gold_total[q] if gold_total else gold[q]) for q in Q} for n in judges}
    per_q["LUAR alone"] = {q: ndcg10([r["doc_id"] for r in Q[q]], gold_total[q] if gold_total else gold[q]) for q in Q}

    groups = {"all": list(Q), "anonymous (not arxiv)": [q for q in Q if src[q] != "arxiv"],
              "arxiv": [q for q in Q if src[q] == "arxiv"]}
    for s in sorted(set(src.values()) - {"arxiv"}):
        groups[s] = [q for q in Q if src[q] == s]
    rng = np.random.default_rng(0)

    def ci(qs, f):
        qs = np.array(qs)
        bs = [f(rng.choice(qs, len(qs))) for _ in range(2000)]
        return np.percentile(bs, [2.5, 97.5])

    print(f"split {a.split}: {len(Q)} queries, {len(rows)} candidate pairs; LUAR top 50 holds "
          f"{sum(len(g) for g in gold.values())} gold")
    for g, qs in groups.items():
        if not qs:
            continue
        print(f"\n== {g}: {len(qs)} queries")
        sonnet_fa = None
        if "Sonnet 5.5" in judges:
            S = judges["Sonnet 5.5"]
            pr = [r for q in qs for r in Q[q]]
            pos = [r for r in pr if r["label"]]
            neg = [r for r in pr if not r["label"]]
            miss = np.mean([not S[(r["qid"], r["doc_id"])] for r in pos]) if pos else float("nan")
            sonnet_fa = np.mean([S[(r["qid"], r["doc_id"])] for r in neg])
            yes = [r for r in pr if S[(r["qid"], r["doc_id"])]]
            prec = np.mean([r["label"] for r in yes]) if yes else float("nan")
            print(f"   Sonnet verdicts: miss {miss:.1%} of {len(pos)} gold, false alarms {sonnet_fa:.1%}, precision {prec:.1%}")
        for n in ["LUAR alone"] + list(judges):
            m = np.mean([per_q[n][q] for q in qs])
            lo, hi = ci(qs, lambda b: np.mean([per_q[n][q] for q in b]))
            extra = ""
            if n in a.qwen:
                S = judges[n]
                pr = [r for q in qs for r in Q[q]]
                y = [r["label"] for r in pr]
                s = [S[(r["qid"], r["doc_id"])] for r in pr]
                extra = f"  AUC {auc(y, s):.3f}"
                if sonnet_fa is not None and sum(y):
                    negs = np.sort([v for v, l in zip(s, y) if not l])[::-1]
                    t = negs[min(len(negs) - 1, int(round(sonnet_fa * len(negs))))]
                    qmiss = np.mean([v <= t for v, l in zip(s, y) if l])
                    extra += f"  miss at Sonnet's false-alarm rate {qmiss:.1%}"
            print(f"   {n:28s} cascade nDCG@10 {m:.3f} [{lo:.3f}, {hi:.3f}]{extra}")
        if "Sonnet 5.5" in judges:
            for n in a.qwen:
                d = lambda b: np.mean([per_q[n][q] - per_q["Sonnet 5.5"][q] for q in b])  # noqa: E731
                lo, hi = ci(qs, d)
                print(f"   {n} - Sonnet: {d(qs):+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--qwen", nargs="*", default=[])
    ap.add_argument("--sonnet")
    main(ap.parse_args())
