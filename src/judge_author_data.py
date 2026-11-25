"""Pairs for the same-author judge: AuthBench train for fine-tuning, dev for choosing settings, test to report.

AuthBench (arXiv 2609.06771, Hugging Face MaoXun/AuthBench at authbench.REVISION) has author-disjoint splits:
no author appears in two of train, dev and test (checked: 0 shared). Labels are real authorship, so a judge
fine-tuned here learns from no LLM's verdicts.

dev and test pairs are exactly the cascade's candidates: LUAR-MUD's top 50 for each query (raw cosine, stable
sort, as authbench.luar_order), labelled by gold. The test task is authbench.py's own (data/authbench_en: 200
English queries, Hamza's filter and seed), so these are the documents Sonnet judges in the cascade arm.
The dev task is built by authbench.build itself, pointed at the dev split (150 queries, same filter and seed).

Training pairs come from train queries with the same filter minus arxiv, so the judge sees only text no model
is likely to have memorized by author: each query's positives, 5 hard negatives sampled from LUAR's top 50
non-positives, and 1 random English negative. Negatives come from a pool of English, non-arxiv train
candidates.

    python judge_author_data.py dev-build                       # data/authbench_dev/   (no API)
    python judge_author_data.py train-build --queries 3000      # data/authbench_train/ (no API)
    OBLIQ_TASK=authbench_dev   python embed.py luar             # LUAR embeddings, local GPU / MPS
    OBLIQ_TASK=authbench_train python embed.py luar
    python judge_author_data.py pairs --task authbench_en --split test
    python judge_author_data.py pairs --task authbench_dev --split dev
    python judge_author_data.py train-pairs
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "authbench_raw"
OUT = ROOT / "judge_author"
SEED = 0


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def eligible(q, gt, cid, allow_arxiv=True):
    """authbench.build's filter: English, 11-500 tokens, not social media, a positive in the pool."""
    return (q["lang"] == "en" and 11 <= int(q["token_length"]) <= 500 and q["genre"].split("/")[0] != "social_media"
            and q["query_id"] in gt and any(p in cid for p in gt[q["query_id"]]["positive_ids"])
            and (allow_arxiv or q["source"] != "arxiv"))


def dev_build(a):
    import authbench as AB
    AB.RAW, AB.NAME, AB.N_QUERIES = RAW / "dev", "authbench_dev", a.queries
    AB.build(a)


def train_build(a):
    """data/authbench_train/: sampled train queries; corpus = English non-arxiv train candidates."""
    Q, C, G = jl(RAW / "train" / "queries.jsonl"), jl(RAW / "train" / "candidates.jsonl"), jl(RAW / "train" / "ground_truth.jsonl")
    gt = {g["query_id"]: g for g in G}
    C = [c for c in C if c["lang"] == "en" and c["source"] != "arxiv"]
    cid = {c["candidate_id"] for c in C}
    el = sorted(q["query_id"] for q in Q if eligible(q, gt, cid, allow_arxiv=False))
    pick = set(random.Random(SEED).sample(el, a.queries))
    out = ROOT / "data" / "authbench_train"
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
    json.dump({"eligible": len(el), "seed": SEED, "queries": meta}, open(out / "meta.json", "w"))
    print(f"train: {len(el)} eligible (no arxiv), sampled {len(qs)}; corpus {len(C)} English non-arxiv candidates")
    print("   by source:", Counter(m["source"] for m in meta.values()).most_common())


def task_data(task):
    d, r = ROOT / "data" / task, ROOT / "runs" / task
    corpus, queries = jl(d / "corpus.jsonl"), jl(d / "queries.jsonl")
    rel = {}
    for line in open(d / "qrels.tsv").read().splitlines()[1:]:
        q, doc, s = line.split("\t")
        if int(s) > 0:
            rel.setdefault(q, set()).add(doc)
    meta = json.load(open(d / "meta.json"))["queries"]
    X, Qe = np.load(r / "luar_doc_emb.npy").astype(np.float32), np.load(r / "luar_query_emb.npy").astype(np.float32)
    assert X.shape[0] == len(corpus) and Qe.shape[0] == len(queries)
    return corpus, queries, rel, meta, X, Qe


def luar_top(X, q, k):
    return np.argsort(-(X @ q), kind="stable")[:k]


def pairs(a):
    """Cascade candidates (LUAR top k) with gold labels."""
    OUT.mkdir(exist_ok=True)
    corpus, queries, rel, meta, X, Qe = task_data(a.task)
    rows, hit = [], 0
    for qi, q in enumerate(queries):
        gold = rel.get(q["_id"], set())
        top = [corpus[i]["_id"] for i in luar_top(X, Qe[qi], a.top)]
        hit += len(gold & set(top))
        for rank, d in enumerate(top):
            rows.append({"qid": q["_id"], "query": q["text"], "doc_id": d, "doc": None, "label": int(d in gold), "kind": "pos" if d in gold else "luar_neg", "rank": rank,
                         "source": meta[q["_id"]]["source"]})
    text = {d["_id"]: d["text"] for d in corpus}
    for r in rows:
        r["doc"] = text[r["doc_id"]]
    with open(OUT / f"pairs_{a.split}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    npos = sum(len(v) for v in rel.values())
    print(f"{a.split}: {len(queries)} queries x top {a.top} = {len(rows)} pairs; LUAR top {a.top} holds {hit}/{npos} "
          f"gold ({hit / npos:.1%})")
    print("   pairs by source:", Counter(r["source"] for r in rows).most_common(),
          "| positives by source:", Counter(r["source"] for r in rows if r["label"]).most_common())


def train_pairs(a):
    OUT.mkdir(exist_ok=True)
    corpus, queries, rel, meta, X, Qe = task_data("authbench_train")
    ids = [d["_id"] for d in corpus]
    text = {d["_id"]: d["text"] for d in corpus}
    rows, kinds = [], Counter()
    for qi, q in enumerate(queries):
        rng = random.Random(f"{SEED}-{q['_id']}")
        gold = rel.get(q["_id"], set())
        top = [ids[i] for i in luar_top(X, Qe[qi], 50) if ids[i] not in gold]
        hard = rng.sample(top, min(a.hard, len(top)))
        rand = []
        while len(rand) < a.random:
            d = rng.choice(ids)
            if d not in gold and d not in hard and d not in rand:
                rand.append(d)
        for kind, docs, y in (("pos", sorted(gold), 1), ("luar_neg", hard, 0), ("random", rand, 0)):
            for d in docs:
                rows.append({"qid": q["_id"], "query": q["text"], "doc_id": d, "doc": text[d], "label": y, "kind": kind,
                             "source": meta[q["_id"]]["source"]})
                kinds[kind] += 1
    random.Random(SEED).shuffle(rows)
    with open(OUT / "pairs_train.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"train: {len(queries)} queries, {len(rows)} pairs, {dict(kinds)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["dev-build", "train-build", "pairs", "train-pairs"])
    ap.add_argument("--queries", type=int, default=0, help="dev-build: default 150; train-build: default 3000")
    ap.add_argument("--task", help="pairs: data/<task> with runs/<task>/luar_*_emb.npy")
    ap.add_argument("--split", help="pairs: output name, judge_author/pairs_<split>.jsonl")
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--hard", type=int, default=5)
    ap.add_argument("--random", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "dev-build":
        a.queries = a.queries or 150
    if a.cmd == "train-build":
        a.queries = a.queries or 3000
    {"dev-build": dev_build, "train-build": train_build, "pairs": pairs, "train-pairs": train_pairs}[a.cmd](a)
