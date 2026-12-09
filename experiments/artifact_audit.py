"""Is the feedback loop's Writing-Style gain authorship, or separating query/gold snippets from filler?

Evaluation only, real queries, no API calls and no tuning: everything comes from the saved run-3 rankings
(runs/writing/qac_live_run3_queries.jsonl, which holds run 2's records on its 144 queries), the cached Sonnet
verdicts (run 2 via OpenRouter, run 3 via Prime), gold qrels and the benchmark's excluded ids. Rankings that
need more than the saved top 100 are rebuilt by replaying the arms from the cached verdicts, and the replay is
checked against the saved top 100.

Definitions, per query:
  non-filler   the 513 docs that are a query snippet or gold for some query (all 513 are gold for some query)
  gold         the query's qrels (4-19 docs)
  banned       the query's excluded ids (1-3 docs), removed from every ranking and count
  wrong-author non-filler   non-filler, not gold, not banned
  filler       the other 9,876 docs
CIs resample the 55 query authors (connected components of each query's gold and banned docs), 10,000 times.

Author-blind rules (query-independent, fixed here before they were first run, no free parameters; the two
features and their directions come from the earlier diagnostic that filler is shorter and denser):
  length       longer docs first (log character count)
  density      lower LUAR neighbour density first (mean raw LUAR cosine to the 10 nearest other docs)
  both         z(log length) - z(density), equal weights

    OBLIQ_TASK=writing python experiments/artifact_audit.py
"""
import random
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "src")]  # experiments/, src/
import feedback as F
import qac_live as L
import qac_sim as S
from common import REAL, TASK, load, load_embeddings, ndcg, read_jsonl, recall
from verifier import PROMPT

assert TASK == REAL, "artifact_audit.py evaluates the real queries: OBLIQ_TASK=writing"
NB = 10000
rng = np.random.default_rng(0)


# ---------------------------------------------------------------- data

ids, X, Qe, order, text, qtext = L.data_real()
style = load_embeddings("style", REAL)
nonfiller = set()
for it in order:
    nonfiller |= set(it["gold"]) | set(it["ban"].tolist())
NF = np.zeros(len(ids), bool)
NF[list(nonfiller)] = True
assert NF.sum() == 513

parent = {}


def find(x):
    while parent.setdefault(x, x) != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


for it in order:
    docs = sorted(it["gold"]) + it["ban"].tolist()
    for d in docs[1:]:
        parent[find(docs[0])] = find(d)
author = {it["qid"]: find(int(it["ban"][0])) for it in order}
authors = sorted(set(author.values()))
aidx = np.array([authors.index(author[it["qid"]]) for it in order])
# qrels completeness within an author: a same-author snippet that is not gold would be miscounted as wrong-author
comp = {}
for d in nonfiller:
    comp.setdefault(find(d), set()).add(d)
incomplete = sum(len(comp[author[it["qid"]]] - set(it["gold"]) - set(it["ban"].tolist())) for it in order)

recs = {r["qid"]: r["arms"] for r in read_jsonl(L.RUNS / L.RUN3_QUERIES)}
assert set(recs) == {it["qid"] for it in order}
cache, backend = {}, {}
for f, b in (("qac_live_final.jsonl", "openrouter"), (L.RUN3_CACHE, "prime")):
    for r in read_jsonl(L.RUNS / f):
        for d, y in zip(r["docs"], r["verdicts"]):
            cache[(r["qid"], d)], backend[(r["qid"], d)] = y, b
pos = {d: i for i, d in enumerate(ids)}


def cat(it, d):
    """0 gold, 1 wrong-author non-filler, 2 filler (d is a row index; banned docs never reach here)."""
    return 0 if d in it["gold"] else (1 if NF[d] else 2)


# ---------------------------------------------------------------- clustered bootstrap

def cl_mean(v):
    """Mean of per-query values with an author-clustered 95% CI."""
    v = np.asarray(v, float)
    s = np.bincount(aidx, v, len(authors))
    n = np.bincount(aidx, None, len(authors))
    b = rng.integers(0, len(authors), (NB, len(authors)))
    m = s[b].sum(1) / n[b].sum(1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def cl_ratio(num, den):
    """sum(num) / sum(den) over queries, with an author-clustered 95% CI."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    sn, sd = np.bincount(aidx, num, len(authors)), np.bincount(aidx, den, len(authors))
    b = rng.integers(0, len(authors), (NB, len(authors)))
    r = sn[b].sum(1) / np.maximum(sd[b].sum(1), 1e-12)
    return num.sum() / den.sum(), np.percentile(r, 2.5), np.percentile(r, 97.5)


def fmt(t, p=3):
    return f"{t[0]:.{p}f} [{t[1]:.{p}f}, {t[2]:.{p}f}]"


def fmt_pct(t):
    return f"{t[0]:.1%} [{t[1]:.1%}, {t[2]:.1%}]"


# ---------------------------------------------------------------- full rankings

P0, Pq0 = S.transform(X, Qe, None)  # raw LUAR, the 0.207 first stage


def luar_scores(it):
    s = P0 @ Pq0[it["qi"]]
    s[it["ban"]] = -np.inf
    return s


def full_order(run, it):
    """Every non-banned doc in the arm's final order: verified yes, unjudged, verified no; each by score."""
    group = np.ones(len(run.score), np.int8)
    for d, y in run.lab.items():
        group[d] = 0 if y == 1 else 2
    group[it["ban"]] = 3
    o = np.lexsort((-run.score, group))
    return o[group[o] < 3]


class Cached:
    def judge(self, qid, query, docs, text):
        return [cache[(qid, d)] for d in docs]


ARMS = L.arms3()
L.warm(ARMS, X, Qe, style)
full = {"LUAR": {}, "cascade": {}, "loop": {}, "robust": {}}
mismatch = 0
for it in order:
    pub = {k: it[k] for k in ("qid", "qi", "ban")}
    full["LUAR"][it["qid"]] = np.argsort(-luar_scores(it), kind="stable")[: len(ids) - len(it["ban"])]
    for name, (m, hp) in ARMS.items():
        run = F.RobustRocchio(hp, pub, X, Qe, *style) if m == "robust" else S.Run(m, hp, pub, X, Qe, S.QUERY_IS_DOC)
        sched = run.schedule if m == "robust" else L.DEFAULT_SCHEDULE
        orc = L.Oracle(pub, ids, Cached(), qtext[it["qi"]], text, L.BUDGET)
        for t in range(len(sched)):
            docs = run.pick(t)
            run.observe(docs, orc(docs))
        o = full_order(run, it)
        mismatch += [ids[i] for i in o[:100]] != recs[it["qid"]][name]["rankings"][-1]
        mismatch += [ids[d] for d in orc.order] != recs[it["qid"]][name]["asked"]
        full[name][it["qid"]] = o
assert mismatch == 0, f"replay differs from the saved run on {mismatch} arm-queries"


def metrics(o, it, nf_only=False):
    if nf_only:
        o = o[NF[o]]
    r = [ids[i] for i in o[:100]]
    return ndcg(r, it["rel"]), recall(r, it["rel"], 100)


# ---------------------------------------------------------------- report

def main():
    print(f"== Setup: {len(order)} queries from {len(authors)} authors; 513 non-filler docs, {len(ids) - 513} filler; "
          f"qrels-incomplete same-author pairs: {incomplete}; replay of all arms from cached verdicts reproduces the saved "
          f"run (top 100 and judged docs) on every query")

    # 1 ----------------------------------------------------------------
    print("\n== 1. LUAR restricted to the 513 non-filler docs (oracle filler removal; banned docs removed)")
    full_m = np.array([metrics(full["LUAR"][it["qid"]], it) for it in order])
    nf_m = np.array([metrics(full["LUAR"][it["qid"]], it, nf_only=True) for it in order])
    rand = []
    for it in order:
        cand = np.flatnonzero(NF)
        cand = cand[~np.isin(cand, it["ban"])]
        rand.append(np.mean([ndcg([ids[i] for i in rng.permutation(cand)[:10]], it["rel"]) for _ in range(50)]))
    print(f"   LUAR, full corpus      nDCG@10 {fmt(cl_mean(full_m[:, 0]))}   R@100 {fmt(cl_mean(full_m[:, 1]))}")
    print(f"   LUAR, non-filler only  nDCG@10 {fmt(cl_mean(nf_m[:, 0]))}   R@100 {fmt(cl_mean(nf_m[:, 1]))}")
    print(f"   difference             nDCG@10 {fmt(cl_mean(nf_m[:, 0] - full_m[:, 0]), 3)}")
    print(f"   random order of the non-filler docs (perfect separation, no authorship): nDCG@10 {fmt(cl_mean(rand))}")

    # 2 ----------------------------------------------------------------
    print("\n== 2. What each system puts in its top 10, top 100 and judged 50 (mean docs per query, author-clustered CI)")
    print("   (LUAR's judged 50 = its top 50 = the cascade's judged docs; loop = run 2's frozen loop, all 512 via run 3)")
    for name in ("LUAR", "cascade", "loop", "robust"):
        for lab, sel in (("top 10", lambda o, q: o[:10]), ("top 100", lambda o, q: o[:100]),
                         ("judged 50", lambda o, q: (o[:50] if name == "LUAR" else
                                                    np.array([pos[d] for d in recs[q][name]["asked"]])))):
            c = np.array([[sum(cat(it, d) == k for d in sel(full[name][it["qid"]], it["qid"])) for k in range(3)] for it in order])
            print(f"   {name:8s} {lab:9s}  gold {fmt(cl_mean(c[:, 0]), 2):22s} wrong-author non-filler "
                  f"{fmt(cl_mean(c[:, 1]), 2):22s} filler {fmt(cl_mean(c[:, 2]), 2)}")
    print("\n   Sonnet's yes-rate by document type (verdicts in each arm's 50 judged docs; 'all' = every unique cached verdict)")
    for name in ("cascade", "loop", "robust", "all"):
        num, den = np.zeros((len(order), 3)), np.zeros((len(order), 3))
        for qn, it in enumerate(order):
            pairs = (zip(recs[it["qid"]][name]["asked"], recs[it["qid"]][name]["verdicts"]) if name != "all" else
                     [(d, y) for (q, d), y in cache.items() if q == it["qid"]])
            for d, y in pairs:
                k = cat(it, pos[d])
                num[qn, k] += y
                den[qn, k] += 1
        cells = [f"{lab} {fmt_pct(cl_ratio(num[:, k], den[:, k]))} (n={int(den[:, k].sum())})"
                 for k, lab in ((0, "gold"), (1, "wrong-author non-filler"), (2, "filler"))]
        print(f"   {name:8s} " + " | ".join(cells))

    print("\n   The decisive comparison: the same rankings with filler removed (non-filler only), nDCG@10")
    nfm = {n: np.array([metrics(full[n][it["qid"]], it, nf_only=True)[0] for it in order]) for n in full}
    fm = {n: np.array([metrics(full[n][it["qid"]], it)[0] for it in order]) for n in full}
    for n in full:
        print(f"   {n:8s} full corpus {fmt(cl_mean(fm[n]))}   non-filler only {fmt(cl_mean(nfm[n]))}")
    for a, b in (("cascade", "LUAR"), ("loop", "LUAR"), ("loop", "cascade"), ("robust", "loop"), ("robust", "cascade")):
        print(f"   {a} - {b}:  full corpus {fmt(cl_mean(fm[a] - fm[b]))}   non-filler only {fmt(cl_mean(nfm[a] - nfm[b]))}")

    # 3 ----------------------------------------------------------------
    print("\n== 3. Author-blind, query-independent rules (fixed in advance; one ranking for every query)")
    corpus = load()[0]
    loglen = np.log(np.array([len(d["text"]) for d in corpus], float))
    dens = np.empty(len(ids), np.float32)
    for i in range(0, len(ids), 1000):
        Sb = P0[i:i + 1000] @ P0.T
        Sb[np.arange(len(Sb)), np.arange(i, i + len(Sb))] = -np.inf
        dens[i:i + 1000] = np.partition(Sb, -10, axis=1)[:, -10:].mean(1)
    z = lambda v: (v - v.mean()) / v.std()  # noqa: E731
    rules = {"length": z(loglen), "density": -z(dens), "both": z(loglen) - z(dens)}
    for name, s in rules.items():
        o = np.argsort(-s)
        ranks = np.empty(len(s))  # Mann-Whitney AUC: P(non-filler doc scores above a filler doc)
        ranks[np.argsort(s)] = np.arange(1, len(s) + 1)
        auc = (ranks[NF].sum() - NF.sum() * (NF.sum() + 1) / 2) / (NF.sum() * (~NF).sum())
        m = []
        for it in order:
            oo = o[~np.isin(o, it["ban"])]
            m.append(metrics(oo, it))
        m = np.array(m)
        top513 = NF[o[:513]].mean()
        print(f"   {name:8s} separates non-filler from filler with AUC {auc:.3f} ({top513:.0%} of its top 513 are non-filler) | "
              f"nDCG@10 {fmt(cl_mean(m[:, 0]))}  R@100 {fmt(cl_mean(m[:, 1]))}")

    # 4 ----------------------------------------------------------------
    print("\n== 4. Prime vs OpenRouter")
    print("   Request: identical by construction. verifier.Prime subclasses verifier.OpenRouter and changes only the URL and key; "
          "both send model anthropic/claude-sonnet-5.5, max_tokens 16000, reasoning effort medium, the same strict JSON "
          "schema and the same prompt (verifier.PROMPT, candidates shuffled by a fixed seed). Not recorded: the response's "
          "model id (only the provider field; Prime reports none).")
    for f, b in (("qac_live_final.jsonl", "OpenRouter (run 2)"), (L.RUN3_CACHE, "Prime (run 3)")):
        rs = read_jsonl(L.RUNS / f)
        chars, toks, comp, reas, bad = [], [], [], [], 0
        for r in rs:
            c = sorted(r["docs"])
            random.Random(r["qid"] + "|" + ",".join(c)).shuffle(c)
            qi = next(it["qi"] for it in order if it["qid"] == r["qid"])
            prompt = PROMPT.format(k=len(c), query=qtext[qi], cands="\n\n".join(f"[{j + 1}] {text[d]}" for j, d in enumerate(c)))
            ok = c == r["docs"] and len(r["verdicts"]) == len(r["docs"]) and r["prompt_tokens"] and r["completion_tokens"]
            bad += not ok
            chars.append(len(prompt))
            toks.append(r["prompt_tokens"])
            comp.append(r["completion_tokens"] / len(r["docs"]))
            reas.append(r["reasoning_tokens"] or 0)
        chars, toks = np.array(chars), np.array(toks)
        slope = np.polyfit(chars, toks, 1)
        print(f"   {b:20s} {len(rs)} cached calls; anomalous records (doc order, verdict count, missing usage) {bad}; "
              f"prompt tokens = {slope[0]:.4f} x chars + {slope[1]:.0f} (rebuilt prompts); completion tokens per candidate "
              f"median {np.median(comp):.1f}; reasoning tokens > 0 in {int((np.array(reas) > 0).sum())} calls")
    print("   Failed attempts: not recoverable. The verifier keeps only successful calls; an empty, error, truncated or "
          "unparseable reply (anything that is not JSON whose ids are exactly 1..k) was retried, and no query failed in "
          "either run's log. Every cached verdict therefore came from a reply that parsed strictly; there was no lenient parsing.")
    first = {it["qid"] for it in order[:144]}
    print("\n   Miss rate on gold (verdict 'no' on a gold doc), author-clustered CIs:")
    for lab, arm in (("cascade candidates (LUAR top 50)", "cascade"), ("loop candidates", "loop")):
        for part, qs, bk in (("first 144, OpenRouter", first, "openrouter"), ("other 368, Prime", None, "prime")):
            num, den = np.zeros(len(order)), np.zeros(len(order))
            for qn, it in enumerate(order):
                if (it["qid"] in first) != (qs is not None):
                    continue
                for d, y in zip(recs[it["qid"]][arm]["asked"], recs[it["qid"]][arm]["verdicts"]):
                    if pos[d] in it["gold"]:
                        assert backend[(it["qid"], d)] == bk
                        den[qn] += 1
                        num[qn] += 1 - y
            print(f"   {lab:34s} {part:22s} {fmt_pct(cl_ratio(num, den))}  (gold judged {int(den.sum())})")
    # within-author paired comparison on cascade candidates: authors appear in both parts
    per = {}
    for it in order:
        k = "or" if it["qid"] in first else "pr"
        a = author[it["qid"]]
        for d, y in zip(recs[it["qid"]]["cascade"]["asked"], recs[it["qid"]]["cascade"]["verdicts"]):
            if pos[d] in it["gold"]:
                per.setdefault(a, {"or": [0, 0], "pr": [0, 0]})[k][0] += 1 - y
                per.setdefault(a, {"or": [0, 0], "pr": [0, 0]})[k][1] += 1
    both = [a for a in per if per[a]["or"][1] and per[a]["pr"][1]]
    diffs = np.array([per[a]["pr"][0] / per[a]["pr"][1] - per[a]["or"][0] / per[a]["or"][1] for a in both])
    b = rng.integers(0, len(both), (NB, len(both)))
    print(f"   within author, cascade candidates, Prime - OpenRouter miss rate: {diffs.mean():+.1%} "
          f"[{np.percentile(diffs[b].mean(1), 2.5):+.1%}, {np.percentile(diffs[b].mean(1), 97.5):+.1%}] over the {len(both)} "
          f"authors judged in both parts")


def oracle_separation():
    """Upper bound for pure separation on the verdict budget: remove all filler perfectly (using qrels), then judge
    LUAR's top 50 of what remains with Sonnet's cached verdicts. Uncached verdicts are bounded both ways: counted
    as 'no' (lower bound) and as perfect (upper bound; uses gold). No API calls."""
    print("\n== 5. Oracle-separation cascade (perfect filler removal, then Sonnet judges LUAR's top 50 non-filler docs)")
    lo_m, hi_m, gold_j, cov = [], [], [], []
    for it in order:
        o = full["LUAR"][it["qid"]]
        o = o[NF[o]]
        judged, rest = o[:50], o[50:]
        hits = [cache.get((it["qid"], ids[d])) for d in judged]
        cov.append(np.mean([h is not None for h in hits]))
        gold_j.append(sum(d in it["gold"] for d in judged))
        for bound, store in (("lo", lo_m), ("hi", hi_m)):
            ys = [h if h is not None else (0 if bound == "lo" else int(d in it["gold"])) for d, h in zip(judged, hits)]
            yes = [d for d, y in zip(judged, ys) if y]  # verified yes first, in LUAR order; then unjudged; no's dropped below
            no = [d for d, y in zip(judged, ys) if not y]
            r = [ids[d] for d in (yes + list(rest) + no)][:100]
            store.append(ndcg(r, it["rel"]))
    print(f"   gold among the 50 judged: {fmt(cl_mean(gold_j), 2)} per query (cascade 2.59, loop 4.72, robust 5.47)")
    print(f"   cached Sonnet verdicts cover {np.mean(cov):.0%} of these judgments")
    print(f"   nDCG@10, non-filler pool: uncached = 'no' {fmt(cl_mean(lo_m))} | uncached = perfect {fmt(cl_mean(hi_m))}")
    print(f"   compare (non-filler only): cascade 0.433, loop 0.585, robust 0.635")


if __name__ == "__main__":
    main()
    oracle_separation()
