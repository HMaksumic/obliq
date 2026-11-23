"""The frozen Writing-Style pipeline on AuthBench (arXiv 2609.06771): evaluation only, no tuning on AuthBench.

Data: Hugging Face MaoXun/AuthBench at revision 375b3b1e (official test split), downloaded to
data/authbench_raw/test/. Protocol, from the official code (eval/evaluators.py, candidate_pool="all") and the
paper: each query is ranked against the full within-split candidate pool (all 21,808 test candidates, every
language); queries are not in the pool, so nothing is excluded; positives are the query author's candidates
(1-2 per query).

Query subset (fixed before any result): English, 11-500 tokens (AuthBench's medium and long buckets), primary
genre not social_media (LUAR-MUD was trained on Reddit), at least one positive in the pool; 200 sampled with
random.Random(0) from the sorted eligible query ids.

Arms, frozen exactly as in run 3 (results/run3_robust_FROZEN.md): LUAR alone (raw LUAR-MUD cosine), cascade
(Sonnet yes/no on LUAR's top 50, rounds of 25), robust Rocchio (feedback.CANDIDATE_B; its centering, CSLS and
Style-Embedding statistics are computed on the candidate pool). Same verifier prompt, model, effort, 3,000-
character cut and budget of 50.

    python authbench.py build                    # task folder data/authbench_en/ (no API)
    OBLIQ_TASK=authbench_en python embed.py luar style
    OBLIQ_TASK=authbench_en python authbench.py overlap    # Blog Authorship overlap with our tuning data
    OBLIQ_TASK=authbench_en python authbench.py luar       # LUAR alone (no API)
    OBLIQ_TASK=authbench_en python authbench.py estimate   # API cost, simulated verdicts (no API)
    OBLIQ_TASK=authbench_en python authbench.py run --final --backend prime --max-usd X   # needs approval
    OBLIQ_TASK=authbench_en python authbench.py report
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from common import ROOT, TASK, data_dir, gold_items, load, load_embeddings, load_qrels, read_json, read_jsonl, runs_dir

NAME = "authbench_en"
RAW = ROOT / "data" / "authbench_raw" / "test"
REVISION = "375b3b1e341c129ba9fdb02266ca379229dff79c"
N_QUERIES, SEED = 200, 0
PLAN = ROOT / "results" / "authbench.md"
CACHE, QUERIES_DONE = "verdicts.jsonl", "queries_done.jsonl"
NB = 10000


def primary(genre):
    return genre.split("/")[0] if isinstance(genre, str) else str(genre)


# ---------------------------------------------------------------- build (no API)

def build(a):
    rd = lambda f: [json.loads(l) for l in open(RAW / f) if l.strip()]  # noqa: E731
    Q, C, G = rd("queries.jsonl"), rd("candidates.jsonl"), rd("ground_truth.jsonl")
    cid = {c["candidate_id"] for c in C}
    gt = {g["query_id"]: g for g in G}
    assert not {q["query_id"] for q in Q} & cid, "queries overlap the candidate pool"
    eligible = sorted(q["query_id"] for q in Q
                      if q["lang"] == "en" and 11 <= int(q["token_length"]) <= 500 and primary(q["genre"]) != "social_media"
                      and q["query_id"] in gt and any(p in cid for p in gt[q["query_id"]]["positive_ids"]))
    pick = set(random.Random(SEED).sample(eligible, N_QUERIES))
    out = data_dir(NAME)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "corpus.jsonl", "w") as f:
        for c in C:
            f.write(json.dumps({"_id": c["candidate_id"], "text": c["content"]}) + "\n")
    qs = [q for q in Q if q["query_id"] in pick]
    with open(out / "queries.jsonl", "w") as f:
        for q in qs:
            f.write(json.dumps({"_id": q["query_id"], "text": q["content"]}) + "\n")
    with open(out / "qrels.tsv", "w") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        for q in qs:
            f.writelines(f"{q['query_id']}\t{p}\t1\n" for p in gt[q["query_id"]]["positive_ids"] if p in cid)
    json.dump({q["query_id"]: [] for q in qs}, open(out / "per_query_excluded_ids.json", "w"))
    meta = {q["query_id"]: {"source": q["source"], "genre": q["genre"], "token_length": int(q["token_length"]),
                            "author_id": gt[q["query_id"]]["author_id"]} for q in qs}
    json.dump({"revision": REVISION, "eligible": len(eligible), "seed": SEED, "queries": meta}, open(out / "meta.json", "w"))
    print(f"eligible queries {len(eligible)}; sampled {len(qs)} with random.Random({SEED}); candidates {len(C)} (all languages)")
    print("   by source:", Counter(m["source"] for m in meta.values()).most_common())
    print("   by length:", Counter("medium" if m["token_length"] <= 100 else "long" for m in meta.values()))
    print("   positives per query:", Counter(sum(1 for p in gt[q]["positive_ids"] if p in cid) for q in pick))
    print("   distinct authors:", len({m["author_id"] for m in meta.values()}))


# ---------------------------------------------------------------- shared

def setup():
    assert TASK == NAME, f"OBLIQ_TASK={NAME}"
    corpus, queries, excluded = load()
    X, Qe = load_embeddings("luar")
    style = load_embeddings("style")
    ids, items = gold_items(corpus, queries, excluded, load_qrels())
    meta = read_json(data_dir() / "meta.json")["queries"]
    assert len(items) == len(queries) == N_QUERIES
    from verifier import norm
    text = {d["_id"]: norm(d["text"]) for d in corpus}
    qtext = [norm(q["text"]) for q in queries]
    return corpus, queries, ids, items, X, Qe, style, meta, text, qtext


def author_index(items, meta):
    authors = sorted({meta[it["qid"]]["author_id"] for it in items})
    return np.array([authors.index(meta[it["qid"]]["author_id"]) for it in items]), len(authors)


def cl_mean(v, aidx, na, rng):
    v = np.asarray(v, float)
    s, n = np.bincount(aidx, v, na), np.bincount(aidx, None, na)
    b = rng.integers(0, na, (NB, na))
    m = s[b].sum(1) / n[b].sum(1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def query_metrics(order, gold):
    """nDCG@10, R@100, S@5, nDCG@5, MRR from a full ranking (row indices) and the gold row set, as AuthBench defines them."""
    hit = np.isin(order[:100], list(gold))
    out = []
    for k in (10, 5):
        idcg = sum(1 / np.log2(i + 2) for i in range(min(len(gold), k)))
        out.append((hit[:k] / np.log2(np.arange(2, k + 2))).sum() / idcg)
    first = int(np.flatnonzero(np.isin(order, list(gold)))[0]) + 1
    return {"ndcg@10": out[0], "recall@100": hit.sum() / len(gold), "success@5": float(hit[:5].any()),
            "ndcg@5": out[1], "mrr": 1 / first}


METRICS = ("ndcg@10", "recall@100", "success@5", "ndcg@5", "mrr")


def full_order(run, it):
    group = np.ones(len(run.score), np.int8)
    for d, y in run.lab.items():
        group[d] = 0 if y == 1 else 2
    group[it["ban"]] = 3
    o = np.lexsort((-run.score, group))
    return o[group[o] < 3]


def make_run(m, hp, it, X, Qe, style):
    import feedback as F
    import qac_sim as S
    pub = {k: it[k] for k in ("qid", "qi", "ban")}
    return F.RobustRocchio(hp, pub, X, Qe, *style) if m == "robust" else S.Run(m, hp, pub, X, Qe, S.QUERY_IS_DOC)


def arms():
    import feedback as F
    import qac_live as L
    return {"cascade": L.CASCADE, "robust": ("robust", F.CANDIDATE_B)}


def luar_order(it, X, Qe):
    import qac_sim as S
    P, Pq = S.transform(X, Qe, None)
    s = P @ Pq[it["qi"]]
    s[it["ban"]] = -np.inf
    return np.argsort(-s, kind="stable")


# ---------------------------------------------------------------- overlap with our Blog Authorship tuning data

def overlap(a):
    """Does AuthBench's test split reuse Blog Authorship posts that our synthetic tuning sets drew from?
    Compares 12-word shingles of AuthBench blog texts (all test queries and candidates) with writing_synth and
    writing_synth2 (the robust arm was selected on writing_synth2)."""
    def shingles(t, n=12):
        w = re.sub(r"\s+", " ", t.lower()).split()
        return {" ".join(w[i:i + n]) for i in range(0, max(1, len(w) - n + 1))}
    rd = lambda f: [json.loads(l) for l in open(RAW / f) if l.strip()]  # noqa: E731
    blog = [(r.get("query_id") or r.get("candidate_id"), r["content"]) for f in ("queries.jsonl", "candidates.jsonl")
            for r in rd(f) if r["source"] == "blog_authorship"]
    sample_q = set(read_json(data_dir() / "meta.json")["queries"])
    for task in ("writing_synth", "writing_synth2"):
        if not (data_dir(task) / "corpus.jsonl").exists():
            print(f"   {task}: not on this machine (synth_writing.py builds it); skipped")
            continue
        idx = {}
        for d in read_jsonl(data_dir(task) / "corpus.jsonl"):
            for s in shingles(d["text"]):
                idx.setdefault(s, d["_id"])
        hit = {bid for bid, t in blog if len(t.split()) >= 12 and any(s in idx for s in shingles(t))}
        print(f"   {task}: {len(hit)} of {len(blog)} AuthBench test blog texts share a 12-word run with it; "
              f"{len(hit & sample_q)} of them are among our {N_QUERIES} sampled queries")


# ---------------------------------------------------------------- LUAR alone (no API)

def luar(a):
    corpus, queries, ids, items, X, Qe, style, meta, text, qtext = setup()
    aidx, na = author_index(items, meta)
    rng = np.random.default_rng(0)
    m = [query_metrics(luar_order(it, X, Qe), it["gold"]) for it in items]
    print(f"== LUAR alone, {len(items)} AuthBench queries ({na} authors), pool {len(ids)} candidates")
    for k in METRICS:
        t = cl_mean([x[k] for x in m], aidx, na, rng)
        print(f"   {k:11s} {t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]")
    for src in sorted({meta[it['qid']]['source'] for it in items}):
        sel = [x for x, it in zip(m, items) if meta[it["qid"]]["source"] == src]
        print(f"   {src:16s} n={len(sel):3d}  nDCG@10 {np.mean([x['ndcg@10'] for x in sel]):.3f}  S@5 {np.mean([x['success@5'] for x in sel]):.3f}")


# ---------------------------------------------------------------- cost estimate (no API)

def estimate(a):
    """Run both arms with a simulated verifier (gold with misses and false alarms; no API) through the real
    Verifier, so judged-doc overlap and call structure are exact; price every call from its rebuilt prompt with
    the token rate measured on run 3's Prime calls (0.3127 tokens per character + 331) and 14.5 completion tokens
    per candidate, at $2 / $10 per million tokens."""
    import qac_live as L
    from verifier import Reply, Verifier
    corpus, queries, ids, items, X, Qe, style, meta, text, qtext = setup()
    gold = {it["qid"]: {ids[g] for g in it["gold"]} for it in items}
    ar = arms()
    L.warm(ar, X, Qe, style)
    for miss, fa in ((0.12, 0.05), (0.12, 0.02), (0.12, 0.10)):
        class Sim:
            name = "sim"

            def __call__(self, prompt):
                k = int(re.search(r"QUERY passage and (\d+) CANDIDATE", prompt).group(1))
                return Reply(json.dumps({"items": [{"id": j, "same_author": False} for j in range(1, k + 1)]}), True,
                             (0.3127 * len(prompt) + 331) * 2e-6 + 14.5 * k * 10e-6, None, None, None, "sim")

        class SimVerifier(Verifier):
            def call(self, qid, query, new, text_):
                ys = [int(random.Random(f"{qid}|{d}").random() >= miss) if d in gold[qid]
                      else int(random.Random(f"{qid}|{d}").random() < fa) for d in new]
                c = sorted(new)
                random.Random(qid + "|" + ",".join(c)).shuffle(c)
                from verifier import PROMPT
                prompt = PROMPT.format(k=len(c), query=query, cands="\n\n".join(f"[{j + 1}] {text_[d]}" for j, d in enumerate(c)))
                rep = Sim()(prompt)
                with self.lock:
                    self.cost += rep.cost
                    self.calls += 1
                    self.v.update({(qid, d): y for d, y in zip(new, ys)})

        from pathlib import Path
        v = SimVerifier(Path("/dev/null/none"), float("inf"), Sim())
        for it in items:
            L.process(it, ar, ids, X, Qe, v, qtext[it["qi"]], text, style)
        print(f"   simulated verdicts (miss {miss:.0%}, false alarm {fa:.0%}): {v.calls} calls, ${v.cost:.2f} for "
              f"{len(items)} queries (${v.cost / len(items):.4f}/query, both arms)")


# ---------------------------------------------------------------- live run (needs approval) and report

def run(a):
    import qac_live as L
    from verifier import Verifier
    if not a.final:
        raise SystemExit("AuthBench queries are test-only: pass --final")
    if not PLAN.exists() or "config: " not in PLAN.read_text():
        raise SystemExit(f"record the plan in {PLAN.relative_to(ROOT)} before running")
    plan = json.loads(re.search(r"^config: (.*)$", PLAN.read_text(), re.M).group(1))
    import feedback as F
    assert plan["robust"] == F.CANDIDATE_B and plan["queries"] == N_QUERIES and plan["revision"] == REVISION
    corpus, queries, ids, items, X, Qe, style, meta, text, qtext = setup()
    ar = arms()
    L.warm(ar, X, Qe, style)
    verifier = Verifier(runs_dir() / CACHE, a.max_usd, a.backend)
    qpath = runs_dir() / QUERIES_DONE
    done = {r["qid"]: r for r in read_jsonl(qpath)} if qpath.exists() else {}
    order = [items[i] for i in np.random.default_rng(SEED).permutation(len(items))]
    print(f"== AuthBench run: {len(order)} queries, arms {json.dumps(ar)}; backend {a.backend}; {len(done)} done; "
          f"cap ${a.max_usd:.2f}, ${verifier.cost:.2f} spent", flush=True)
    while True:
        todo = [it for it in order if it["qid"] not in done]
        if not todo:
            break
        est = max(np.mean([r["cost"] for r in done.values()]) if done else 0.05, 0.02)
        k = min(a.workers, len(todo))
        while k and verifier.cost + k * est * 1.5 > a.max_usd:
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
    done = {r["qid"]: r["arms"] for r in read_jsonl(qpath)} if qpath.exists() else {}
    fin = [it for it in items if it["qid"] in done]
    if not fin:
        return print("no completed queries")
    cache = {(r["qid"], d): y for r in read_jsonl(runs_dir() / CACHE) for d, y in zip(r["docs"], r["verdicts"])}

    class Cached:
        def judge(self, qid, query, docs, text_):
            return [cache[(qid, d)] for d in docs]

    ar = arms()
    L.warm(ar, X, Qe, style)
    res = {"LUAR": {}, "cascade": {}, "robust": {}}
    for it in fin:
        res["LUAR"][it["qid"]] = query_metrics(luar_order(it, X, Qe), it["gold"])
        for name, (m, hp) in ar.items():
            run_ = make_run(m, hp, it, X, Qe, style)
            orc = L.Oracle({k: it[k] for k in ("qid", "qi", "ban")}, ids, Cached(), qtext[it["qi"]], text, L.BUDGET)
            sched = run_.schedule if m == "robust" else L.DEFAULT_SCHEDULE
            for t in range(len(sched)):
                docs = run_.pick(t)
                run_.observe(docs, orc(docs))
            o = full_order(run_, it)
            assert [ids[i] for i in o[:100]] == done[it["qid"]][name]["rankings"][-1], (it["qid"], name)
            res[name][it["qid"]] = query_metrics(o, it["gold"])
    aidx, na = author_index(fin, meta)
    rng = np.random.default_rng(0)
    print(f"\n== AuthBench, {len(fin)} queries ({na} authors); author-clustered 95% CIs")
    print(f"   {'':9s}" + "".join(f"{k:>24s}" for k in METRICS))
    for name in res:
        cells = [cl_mean([res[name][it['qid']][k] for it in fin], aidx, na, rng) for k in METRICS]
        print(f"   {name:9s}" + "".join(f"   {c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}]" for c in cells))
    for x, y in (("cascade", "LUAR"), ("robust", "LUAR"), ("robust", "cascade")):
        cells = [cl_mean([res[x][it['qid']][k] - res[y][it['qid']][k] for it in fin], aidx, na, rng) for k in METRICS]
        print(f"   {x}-{y:8s}"[:12] + "".join(f"  {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]" for c in cells))
    print("\n   by source (nDCG@10 / S@5):")
    for src in sorted({meta[it['qid']]['source'] for it in fin}):
        sel = [it for it in fin if meta[it["qid"]]["source"] == src]
        print(f"   {src:16s} n={len(sel):3d} " + " | ".join(
            f"{n} {np.mean([res[n][it['qid']]['ndcg@10'] for it in sel]):.3f} / {np.mean([res[n][it['qid']]['success@5'] for it in sel]):.3f}"
            for n in res))
    for name in ar:
        rows = [(y, d in it["rel"]) for it in fin for d, y in zip(done[it["qid"]][name]["asked"], done[it["qid"]][name]["verdicts"])]
        c = L.confusion(rows)
        print(f"   verifier on the {name}'s judgments: misses {c['miss']:.1%} of gold, false alarms {c['false_alarm']:.1%}, precision {c['precision']:.1%}")
    spent = sum(r["cost"] for r in read_jsonl(runs_dir() / CACHE))
    print(f"   cost: ${spent:.2f} for {len(read_jsonl(runs_dir() / CACHE))} calls")


# ---------------------------------------------------------------- free references: all English, and e5 (no API)

E5, E5_REV = "intfloat/multilingual-e5-large", "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3"


def e5_embed(texts, bs=64):
    """multilingual-e5-large exactly as AuthBench's evaluator runs it (eval/runner.py defaults, eval_all_models.sh):
    no query or document prefix, masked mean pooling, L2-normalized, max_length 512 with right truncation, fp32."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    from embed import DEV
    tok = AutoTokenizer.from_pretrained(E5, revision=E5_REV)
    model = AutoModel.from_pretrained(E5, revision=E5_REV).to(DEV).eval()
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), model.config.hidden_size), np.float32)
    with torch.inference_mode():
        for i in range(0, len(texts), bs):
            idx = order[i:i + bs]
            x = tok([texts[j] for j in idx], max_length=512, truncation=True, padding=True, return_tensors="pt").to(DEV)
            h = model(**x).last_hidden_state
            m = x["attention_mask"].unsqueeze(-1).to(h.dtype)
            v = (h * m).sum(1) / m.sum(1).clamp_min(1e-9)
            out[idx] = torch.nn.functional.normalize(v, dim=-1).float().cpu().numpy()
    return out


def english_queries():
    """Every English test query with a positive in the pool, as AuthBench's evaluator keeps them."""
    rd = lambda f: [json.loads(l) for l in open(RAW / f) if l.strip()]  # noqa: E731
    Q, C, G = rd("queries.jsonl"), rd("candidates.jsonl"), rd("ground_truth.jsonl")
    pos = {c["candidate_id"]: i for i, c in enumerate(C)}
    gt = {g["query_id"]: g for g in G}
    qs = [q for q in Q if q["lang"] == "en" and q["query_id"] in gt and any(p in pos for p in gt[q["query_id"]]["positive_ids"])]
    gold = [{pos[p] for p in gt[q["query_id"]]["positive_ids"] if p in pos} for q in qs]
    return qs, gold, [gt[q["query_id"]]["author_id"] for q in qs], C


def english_embed(a):
    import embed
    qs, gold, auth, C = english_queries()
    r = runs_dir()
    texts = [q["content"] for q in qs]
    np.save(r / "luar_allen_query_emb.npy", embed.luar(texts).astype(np.float32))
    print(f"LUAR: {len(qs)} English queries embedded", flush=True)
    if not (r / "e5_doc_emb.npy").exists():
        np.save(r / "e5_doc_emb.npy", e5_embed([c["content"] for c in C]))
        print(f"e5: {len(C)} candidates embedded", flush=True)
    np.save(r / "e5_allen_query_emb.npy", e5_embed(texts))
    print(f"e5: {len(qs)} English queries embedded", flush=True)


def english(a):
    """LUAR and e5 alone on all English test queries (full pool), plus e5 on our 200; author-clustered CIs."""
    qs, gold, auth, C = english_queries()
    r = runs_dir()
    authors = sorted(set(auth))
    aidx = np.array([authors.index(x) for x in auth])
    rng = np.random.default_rng(0)
    sample = set(read_json(data_dir() / "meta.json")["queries"])
    groups = {
        "all English": np.ones(len(qs), bool),
        "our 200": np.array([q["query_id"] in sample for q in qs]),
        "eligible subset (medium/long, not social_media)": np.array(
            [11 <= int(q["token_length"]) <= 500 and primary(q["genre"]) != "social_media" for q in qs]),
        "social_media": np.array([primary(q["genre"]) == "social_media" for q in qs]),
    }
    for b, lo, hi in (("short", 1, 10), ("medium", 11, 100), ("long", 101, 500), ("extra_long", 501, 10 ** 9)):
        groups[f"length {b}"] = np.array([lo <= int(q["token_length"]) <= hi for q in qs])
    keys = ("success@5", "recall@5", "ndcg@5", "mrr", "ndcg@10", "recall@100")
    print(f"== AuthBench test, English queries with a positive in the pool: {len(qs)} ({len(authors)} authors); "
          f"pool {len(C)} candidates (all languages); author-clustered 95% CIs")
    for model in ("luar", "e5"):
        D = np.load(r / f"{model}_doc_emb.npy")
        Qv = np.load(r / f"{model}_allen_query_emb.npy")
        rows = []
        for i in range(len(qs)):
            o = np.argsort(-(D @ Qv[i]), kind="stable")
            m = query_metrics(o, gold[i])
            m["recall@5"] = len(set(o[:5]) & gold[i]) / len(gold[i])
            rows.append(m)
        print(f"\n   {model}")
        for g, mask in groups.items():
            if not mask.any():
                continue
            sel = np.flatnonzero(mask)
            sub_a = aidx[sel]
            ua = np.unique(sub_a)
            remap = np.searchsorted(ua, sub_a)
            cells = []
            for k in keys:
                cells.append(cl_mean([rows[j][k] for j in sel], remap, len(ua), rng))
            print(f"   {g:48s} n={len(sel):5d}  " + "  ".join(f"{k} {c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}]" for k, c in zip(keys, cells)))


def vs_e5(a):
    """Paired comparison on our 200 queries: each arm against multilingual-e5-large alone (author-clustered CIs)."""
    import qac_live as L
    corpus, queries, ids, items, X, Qe, style, meta, text, qtext = setup()
    qs, gold, auth, C = english_queries()
    row = {q["query_id"]: i for i, q in enumerate(qs)}
    D, Qv = np.load(runs_dir() / "e5_doc_emb.npy"), np.load(runs_dir() / "e5_allen_query_emb.npy")
    pos = {d: i for i, d in enumerate(ids)}
    assert [c["candidate_id"] for c in C] == ids
    cache = {(r["qid"], d): y for r in read_jsonl(runs_dir() / CACHE) for d, y in zip(r["docs"], r["verdicts"])}

    class Cached:
        def judge(self, qid, query, docs, text_):
            return [cache[(qid, d)] for d in docs]

    ar = arms()
    L.warm(ar, X, Qe, style)
    res = {"e5": {}, "LUAR": {}, "cascade": {}, "robust": {}}
    for it in items:
        assert gold[row[it["qid"]]] == it["gold"]
        res["e5"][it["qid"]] = query_metrics(np.argsort(-(D @ Qv[row[it["qid"]]]), kind="stable"), it["gold"])
        res["LUAR"][it["qid"]] = query_metrics(luar_order(it, X, Qe), it["gold"])
        for name, (m, hp) in ar.items():
            r_ = make_run(m, hp, it, X, Qe, style)
            orc = L.Oracle({k: it[k] for k in ("qid", "qi", "ban")}, ids, Cached(), qtext[it["qi"]], text, L.BUDGET)
            for t in range(len(r_.schedule if m == "robust" else L.DEFAULT_SCHEDULE)):
                docs = r_.pick(t)
                r_.observe(docs, orc(docs))
            res[name][it["qid"]] = query_metrics(full_order(r_, it), it["gold"])
    aidx, na = author_index(items, meta)
    rng = np.random.default_rng(0)
    keys = ("success@5", "ndcg@5", "mrr", "ndcg@10", "recall@100")
    print(f"== Our {len(items)} queries, paired against multilingual-e5-large alone (author-clustered 95% CIs)")
    for x in ("LUAR", "cascade", "robust"):
        cells = [cl_mean([res[x][it["qid"]][k] - res["e5"][it["qid"]][k] for it in items], aidx, na, rng) for k in keys]
        print(f"   {x:8s} - e5  " + "  ".join(f"{k} {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]" for k, c in zip(keys, cells)))


def checks(a):
    """Integrity checks from the plan, and the headline without the query that overlaps our tuning data."""
    import qac_live as L
    corpus, queries, ids, items, X, Qe, style, meta, text, qtext = setup()
    done = {r["qid"]: r["arms"] for r in read_jsonl(runs_dir() / QUERIES_DONE)}
    calls = read_jsonl(runs_dir() / CACHE)
    cache = {}
    for r in calls:
        for d, y in zip(r["docs"], r["verdicts"]):
            assert (r["qid"], d) not in cache, "doc judged twice"
            cache[(r["qid"], d)] = y
    assert set(done) == {it["qid"] for it in items}
    for it in items:
        luar50 = [ids[i] for i in luar_order(it, X, Qe)[:50]]
        assert done[it["qid"]]["cascade"]["asked"] == luar50, it["qid"]
        for name, arm in done[it["qid"]].items():
            assert len(arm["asked"]) == 50 == len(set(arm["asked"])), (it["qid"], name)
            assert all(cache[(it["qid"], d)] == y for d, y in zip(arm["asked"], arm["verdicts"]))
    print(f"   checks passed: all {len(items)} queries done; each arm judged 50 unique docs; the cascade judged exactly "
          f"LUAR's top 50; every verdict is the cached one and no doc was judged twice ({len(cache)} verdicts, "
          f"{len(calls)} calls, backends {sorted({r['backend'] for r in calls})})")
    rng = np.random.default_rng(0)
    keep = [it for it in items if it["qid"] != "mix_133883"]
    aidx, na = author_index(keep, meta)

    class Cached:
        def judge(self, qid, query, docs, text_):
            return [cache[(qid, d)] for d in docs]

    ar = arms()
    L.warm(ar, X, Qe, style)
    res = {"LUAR": {}, "cascade": {}, "robust": {}}
    for it in keep:
        res["LUAR"][it["qid"]] = query_metrics(luar_order(it, X, Qe), it["gold"])
        for name, (m, hp) in ar.items():
            r_ = make_run(m, hp, it, X, Qe, style)
            orc = L.Oracle({k: it[k] for k in ("qid", "qi", "ban")}, ids, Cached(), qtext[it["qi"]], text, L.BUDGET)
            for t in range(len(r_.schedule if m == "robust" else L.DEFAULT_SCHEDULE)):
                docs = r_.pick(t)
                r_.observe(docs, orc(docs))
            res[name][it["qid"]] = query_metrics(full_order(r_, it), it["gold"])
    print(f"   without mix_133883 ({len(keep)} queries):")
    for name in res:
        print(f"   {name:9s}" + "".join(f"  {k} {np.mean([res[name][it['qid']][k] for it in keep]):.3f}" for k in METRICS))
    for x, y in (("robust", "LUAR"), ("robust", "cascade")):
        c = cl_mean([res[x][it["qid"]]["success@5"] - res[y][it["qid"]]["success@5"] for it in keep], aidx, na, rng)
        n = cl_mean([res[x][it["qid"]]["ndcg@10"] - res[y][it["qid"]]["ndcg@10"] for it in keep], aidx, na, rng)
        print(f"   {x} - {y}: S@5 {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}], nDCG@10 {n[0]:+.3f} [{n[1]:+.3f}, {n[2]:+.3f}]")
    # where verified yeses land: how often the top-1 is a false positive
    for name in ar:
        fp1 = np.mean([done[it["qid"]][name]["rankings"][-1][0] not in it["rel"] and
                       cache.get((it["qid"], done[it["qid"]][name]["rankings"][-1][0])) == 1 for it in items])
        nyes = np.mean([sum(done[it["qid"]][name]["verdicts"]) for it in items])
        print(f"   {name}: mean verified yes per query {nyes:.2f}; rank 1 is a wrongly accepted doc on {fp1:.0%} of queries")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "overlap", "luar", "estimate", "run", "report", "checks", "english-embed", "english", "vs-e5"])
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--backend", default="prime")
    ap.add_argument("--max-usd", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.cmd not in ("build",) and TASK != NAME:
        sys.exit(f"OBLIQ_TASK={NAME} python authbench.py {a.cmd}")
    {"build": build, "overlap": overlap, "luar": luar, "estimate": estimate, "run": run, "report": report, "checks": checks,
     "english-embed": english_embed, "english": english, "vs-e5": vs_e5}[a.cmd](a)
