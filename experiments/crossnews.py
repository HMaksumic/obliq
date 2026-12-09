"""The frozen Writing-Style pipeline on a CrossNews-derived subsample: evaluation only, no tuning on CrossNews.

Data: CrossNews (Ma et al., AAAI 2025), gold split, github.com/mamarcus64/CrossNews raw_data.zip ->
data/crossnews_raw/crossnews_gold.json (SHA-256 451704150959a7e7...). Our subsample, not the paper's protocol:
  - articles only (tweets dropped: median 18 words); articles with "By " in the first 60 characters dropped;
    a leading dateline ("WASHINGTON -", "MUMBAI:") stripped; articles under 60 words dropped
  - authors with at least 10 remaining articles (399 of 500); 10 sampled per author with np.random.default_rng(0)
  - the first sampled article is the query, the other 9 its gold; the corpus is all 3,990 sampled articles and
    each query's own article is excluded from its results
This is exactly the set screened with simulated verdicts in results/crossnews_screen.txt.

Arms, frozen exactly as in run 3 (results/run3_robust_FROZEN.md): LUAR alone (raw LUAR-MUD cosine), cascade
(Sonnet yes/no on LUAR's top 50, rounds of 25), robust Rocchio (feedback.CANDIDATE_B; centering, CSLS and
Style-Embedding statistics computed on this corpus). Same verifier prompt, model, effort, 3,000-character cut and
budget of 50.

    python experiments/crossnews.py build                     # task folder data/crossnews/ (no API)
    OBLIQ_TASK=crossnews python src/embed.py luar style
    OBLIQ_TASK=crossnews python experiments/crossnews.py luar       # LUAR alone (no API)
    OBLIQ_TASK=crossnews python experiments/crossnews.py estimate   # API cost, simulated verdicts (no API)
    OBLIQ_TASK=crossnews python experiments/crossnews.py run --final --backend prime --max-usd X   # needs approval
    OBLIQ_TASK=crossnews python experiments/crossnews.py report
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "src")]  # experiments/, src/
from common import ROOT, TASK, data_dir, gold_items, load, load_embeddings, load_qrels, read_json, read_jsonl, runs_dir

NAME = "crossnews"
RAW = ROOT / "data" / "crossnews_raw" / "crossnews_gold.json"
RAW_SHA256 = "451704150959a7e7cf075666cc64d7f8b150a3de1d646a95a282c78a12e7eafe"
PER, SEED, MIN_WORDS = 10, 0, 60
DATELINE = re.compile(r"^\s*[A-Z][A-Z .,'/&-]{1,40}(\([^)]{0,30}\))?\s*[-–—:]+\s*")
PLAN = ROOT / "results" / "crossnews.md"
CACHE, QUERIES_DONE = "verdicts.jsonl", "queries_done.jsonl"
NB = 10000


def build(a):
    import hashlib
    h = hashlib.sha256()
    with open(RAW, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    assert h.hexdigest() == RAW_SHA256, "crossnews_gold.json differs from the screened download"
    by = {}
    for x in json.load(open(RAW)):
        if x["genre"] != "Article" or "By " in x["text"][:60]:
            continue
        t = DATELINE.sub("", x["text"]).strip()
        if len(t.split()) >= MIN_WORDS:
            by.setdefault(x["author"], []).append((x["id"], t, x["source"]))
    rng = np.random.default_rng(SEED)
    authors = sorted(a_ for a_, v in by.items() if len(v) >= PER)
    out = data_dir(NAME)
    out.mkdir(parents=True, exist_ok=True)
    corpus, queries, qrels, excl, meta = [], [], [], {}, {}
    for a_ in authors:
        picked = [by[a_][j] for j in rng.choice(len(by[a_]), PER, replace=False)]
        for i, t, s in picked:
            corpus.append({"_id": i, "text": t})
        (qi, qt, qs), gold = picked[0], picked[1:]
        qid = f"q{qi}"
        queries.append({"_id": qid, "text": qt})
        qrels += [(qid, g[0]) for g in gold]
        excl[qid] = [qi]
        meta[qid] = {"author": a_, "source": qs}
    with open(out / "corpus.jsonl", "w") as f:
        f.writelines(json.dumps(d) + "\n" for d in corpus)
    with open(out / "queries.jsonl", "w") as f:
        f.writelines(json.dumps(q) + "\n" for q in queries)
    with open(out / "qrels.tsv", "w") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        f.writelines(f"{q}\t{d}\t1\n" for q, d in qrels)
    json.dump(excl, open(out / "per_query_excluded_ids.json", "w"))
    json.dump({"raw_sha256": RAW_SHA256, "per_author": PER, "seed": SEED, "min_words": MIN_WORDS, "queries": meta},
              open(out / "meta.json", "w"))
    print(f"{len(authors)} authors x {PER} = {len(corpus)} articles; {len(queries)} queries, 9 gold each")
    print("   by outlet:", Counter(m["source"] for m in meta.values()).most_common())


# ---------------------------------------------------------------- shared

def setup():
    assert TASK == NAME, f"OBLIQ_TASK={NAME}"
    corpus, queries, excluded = load()
    X, Qe = load_embeddings("luar")
    style = load_embeddings("style")
    ids, items = gold_items(corpus, queries, excluded, load_qrels())
    meta = read_json(data_dir() / "meta.json")["queries"]
    assert len(items) == len(queries) and all(len(it["gold"]) == PER - 1 and len(it["ban"]) == 1 for it in items)
    from verifier import norm
    text = {d["_id"]: norm(d["text"]) for d in corpus}
    qtext = [norm(q["text"]) for q in queries]
    return corpus, queries, ids, items, X, Qe, style, meta, text, qtext


def order_of(items):
    """Fixed processing order: any completed prefix is a random sample of the queries."""
    return [items[i] for i in np.random.default_rng(SEED).permutation(len(items))]


def ci(v, rng):
    v = np.asarray(v, float)
    m = v[rng.integers(0, len(v), (NB, len(v)))].mean(1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def arms():
    import feedback as F
    import qac_live as L
    return {"cascade": L.CASCADE, "robust": ("robust", F.CANDIDATE_B)}


def luar_scores(items, ids, X, Qe):
    import qac_sim as S
    return S.exp0(items, ids, X, Qe, [None])[None]  # (nDCG@10, R@100), same scorer as the Writing runs


def luar(a):
    corpus, queries, ids, items, X, Qe, style, meta, text, qtext = setup()
    nd, r = luar_scores(items, ids, X, Qe)
    print(f"== LUAR alone, {len(items)} CrossNews queries, corpus {len(ids)}: nDCG@10 {nd:.3f}  R@100 {r:.3f}")


# ---------------------------------------------------------------- cost estimate (no API)

def estimate(a):
    """Both arms with simulated verdicts through the real Verifier (exact judged-doc overlap and call structure);
    each call priced from its rebuilt prompt at run 3's measured Prime rate, as in authbench.estimate."""
    import qac_live as L
    from verifier import PROMPT, Reply, Verifier
    corpus, queries, ids, items, X, Qe, style, meta, text, qtext = setup()
    gold = {it["qid"]: {ids[g] for g in it["gold"]} for it in items}
    ar = arms()
    L.warm(ar, X, Qe, style)
    for miss, fa in ((0.12, 0.05), (0.12, 0.10)):
        class SimVerifier(Verifier):
            def call(self, qid, query, new, text_):
                ys = [int(random.Random(f"{qid}|{d}").random() >= miss) if d in gold[qid]
                      else int(random.Random(f"{qid}|{d}").random() < fa) for d in new]
                c = sorted(new)
                random.Random(qid + "|" + ",".join(c)).shuffle(c)
                prompt = PROMPT.format(k=len(c), query=query, cands="\n\n".join(f"[{j + 1}] {text_[d]}" for j, d in enumerate(c)))
                cost = (0.3127 * len(prompt) + 331) * 2e-6 + 14.5 * len(c) * 10e-6
                with self.lock:
                    self.cost += cost
                    self.calls += 1
                    self.v.update({(qid, d): y for d, y in zip(new, ys)})

        class Sim:
            name = "sim"

            def __call__(self, prompt):
                return Reply("{}", True, 0.0, None, None, None, "sim")

        from pathlib import Path
        v = SimVerifier(Path("/dev/null/none"), float("inf"), Sim())
        for it in items:
            L.process(it, ar, ids, X, Qe, v, qtext[it["qi"]], text, style)
        print(f"   simulated verdicts (miss {miss:.0%}, false alarm {fa:.0%}): {v.calls} calls, ${v.cost:.2f} for "
              f"{len(items)} queries (${v.cost / len(items):.4f}/query, both arms)")


# ---------------------------------------------------------------- live run (needs approval) and report

def run(a):
    import feedback as F
    import qac_live as L
    from verifier import Verifier
    if not a.final:
        raise SystemExit("CrossNews queries are test-only: pass --final")
    if not PLAN.exists() or "config: " not in PLAN.read_text():
        raise SystemExit(f"record the plan in {PLAN.relative_to(ROOT)} before running")
    plan = json.loads(re.search(r"^config: (.*)$", PLAN.read_text(), re.M).group(1))
    assert plan["robust"] == F.CANDIDATE_B and plan["backend"] == a.backend and plan["raw_sha256"] == RAW_SHA256
    assert a.max_usd <= plan["cap_usd"], f"--max-usd above the approved cap ${plan['cap_usd']}"
    corpus, queries, ids, items, X, Qe, style, meta, text, qtext = setup()
    ar = arms()
    L.warm(ar, X, Qe, style)
    verifier = Verifier(runs_dir() / CACHE, a.max_usd, a.backend)
    qpath = runs_dir() / QUERIES_DONE
    done = {r["qid"]: r for r in read_jsonl(qpath)} if qpath.exists() else {}
    order = order_of(items)
    print(f"== CrossNews run: {len(order)} queries, arms {json.dumps(ar)}; backend {a.backend}; {len(done)} done; "
          f"cap ${a.max_usd:.2f}, ${verifier.cost:.2f} spent", flush=True)
    while True:
        todo = [it for it in order if it["qid"] not in done]
        if not todo:
            break
        est = max(np.mean([r["cost"] for r in done.values()]) if done else 0.15, 0.05)
        k = min(a.workers, len(todo))
        while k and verifier.cost + k * est * 1.5 > a.max_usd:  # never start a query the budget cannot finish
            k -= 1
        if not k:
            print(f"== Stopped by budget: ${verifier.cost:.2f} of ${a.max_usd:.2f}")
            break
        failed = 0
        with ThreadPoolExecutor(k) as ex:
            fut = {ex.submit(L.process, it, ar, ids, X, Qe, verifier, qtext[it["qi"]], text, style): it for it in todo[:k]}
            for f in as_completed(fut):
                it = fut[f]
                try:
                    r = f.result()
                except Exception as e:
                    print(f"   {it['qid']} failed: {e!r}", flush=True)
                    failed += 1
                    continue
                rec = {"qid": it["qid"], "arms": r, "cost": verifier.qc.get(it["qid"], 0.0)}
                with open(qpath, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                done[it["qid"]] = rec
        print(f"   {len(done)}/{len(order)} queries, ${verifier.cost:.2f}", flush=True)
        if failed:
            break
    report(a)


def report(a):
    import qac_live as L
    corpus, queries, ids, items, X, Qe, style, meta, text, qtext = setup()
    qpath = runs_dir() / QUERIES_DONE
    done = {r["qid"]: r for r in read_jsonl(qpath)} if qpath.exists() else {}
    order = order_of(items)
    fin = [it for it in order if it["qid"] in done]
    if not fin:
        print("no completed queries")
        return
    assert [it["qid"] for it in fin] == [it["qid"] for it in order[:len(fin)]], "completed set is not a prefix"
    res = {q: r["arms"] for q, r in done.items()}
    ar = arms()
    for it in fin:  # integrity: 50 unique, non-excluded judgments per arm; the cascade judged exactly LUAR's top 50
        for name in ar:
            asked = res[it["qid"]][name]["asked"]
            assert len(asked) == len(set(asked)) == 50 and not set(asked) & {ids[b] for b in it["ban"]}
    fs = L.final_scores(fin, res, ar)
    import qac_sim as S
    P, Pq = S.transform(X, Qe, None)
    lu = {}
    for it in fin:
        s = P @ Pq[it["qi"]]
        s[it["ban"]] = -np.inf
        o = [ids[i] for i in np.argsort(-s, kind="stable")[:100]]
        from common import ndcg, recall
        lu[it["qid"]] = (ndcg(o, it["rel"]), recall(o, it["rel"], 100), 0.0)
    rng = np.random.default_rng(0)
    q = [it["qid"] for it in fin]
    print(f"\n== CrossNews subsample, {len(fin)} of {len(order)} queries (one per author), budget 50; 95% CIs resample queries")
    print(f"   {'':10s} {'nDCG@10':>22s} {'R@100':>22s} {'gold found':>12s}")
    for name, f in (("LUAR", lu), ("cascade", fs["cascade"]), ("robust", fs["robust"])):
        nd, r = ci([f[k][0] for k in q], rng), ci([f[k][1] for k in q], rng)
        found = "" if name == "LUAR" else f"{np.mean([f[k][2] for k in q]):.3f}"
        print(f"   {name:10s} {nd[0]:.3f} [{nd[1]:.3f}, {nd[2]:.3f}]   {r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}]   {found:>10s}")
    for a_, b_ in (("cascade", lu), ("robust", lu), ("robust", fs["cascade"])):
        fa, lab = fs[a_], ("LUAR" if b_ is lu else "cascade")
        d = [fa[k][0] - b_[k][0] for k in q]
        t = ci(d, rng)
        print(f"   {a_} - {lab}: nDCG@10 {t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}], better on {sum(x > 0 for x in d)}, "
              f"worse on {sum(x < 0 for x in d)}")
    for name in ar:
        c = L.confusion(L.judgments(fin, res, name))
        print(f"   verifier on the {name}'s judgments: misses {c['miss']:.1%} of gold, false alarms {c['false_alarm']:.1%}, "
              f"precision {c['precision']:.1%}")
    by = Counter(meta[k]["source"] for k in q)
    for src in sorted(by):
        sel = [k for k in q if meta[k]["source"] == src]
        print(f"   {src:18s} n={len(sel):3d}  LUAR {np.mean([lu[k][0] for k in sel]):.3f} | cascade "
              f"{np.mean([fs['cascade'][k][0] for k in sel]):.3f} | robust {np.mean([fs['robust'][k][0] for k in sel]):.3f}")
    print(f"   cost: ${sum(done[k]['cost'] for k in q):.2f} for these {len(fin)} queries")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "luar", "estimate", "run", "report"])
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-usd", type=float, default=0.0)
    ap.add_argument("--backend", default="prime")
    a = ap.parse_args()
    {"build": build, "luar": luar, "estimate": estimate, "run": run, "report": report}[a.cmd](a)
