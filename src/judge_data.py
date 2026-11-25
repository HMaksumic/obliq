"""Labeled (query, tweet) pairs for fine-tuning a small oblique-relevance judge. Synthetic queries only.

The real Twitter queries are test-only and are never read here. Labels come from what the
synthetic-set builders already produced (src/synth_twitter.py, src/tw_implicit.py):

    pos       tweets in qrels_impl.tsv: Sonnet grade 2 for the stance, and Opus says it is implicit
    explicit  tweets in qrels.tsv but not qrels_impl.tsv: they take the stance, but say it outright.
              The real task counts these as wrong, so they are the hardest negatives.
    judged    the rest of the query's rebuilt judging pool: Sonnet read them and gave grade 0 or 1
    random    random tweets outside the query's gold, unjudged (easy negatives; ~0.1% gold rate)

The pool is rebuilt exactly as synth_twitter.py pool() built it (top 31 of dense on the request,
dense neighbors of the seed and BM25 on the seed, seed removed). `pool` reports how many of the
committed positives the rebuilt pool covers, which checks that the rebuild matches the original.

The query split is the one in qac_sim.py (Hamza's verifier-feedback work): queries with implicit
gold, sorted by id, permuted with default_rng(0), first half "tune", second half "eval". Training
uses tune only, so the judge can later be dropped into that loop and scored on its eval split.

    python judge_data.py embed    # Qwen3-Embedding-0.6B over 72k tweets -> runs/twitter/qwen3_doc_emb.npy
    python judge_data.py pool     # -> data/twitter_synth2/pooled_rebuilt.jsonl + coverage check
    python judge_data.py pairs    # -> judge/pairs_{tune,eval}.jsonl
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "data" / "twitter"
SYN = ROOT / "data" / "twitter_synth2"
RUNS = ROOT / "runs" / "twitter"
OUT = ROOT / "judge"
SEED = 0


def jl(p):
    return [json.loads(l) for l in open(p)]


def qrels(p):
    out = {}
    for line in open(p).read().splitlines()[1:]:
        q, d, s = line.split("\t")
        if int(s) > 0:
            out.setdefault(q, []).append(d)  # file order: the seed is each query's first row in qrels.tsv
    return out


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def embed(args):
    import torch
    from sentence_transformers import SentenceTransformer
    RUNS.mkdir(parents=True, exist_ok=True)
    texts = [d["text"] for d in jl(REAL / "corpus.jsonl")]
    dev = device()
    model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device=dev,
                                model_kwargs={"torch_dtype": torch.float16 if dev != "cpu" else torch.float32})
    # Same call as baselines.py (raw text, no prompt); sort by length so batches pad less.
    order = np.argsort([len(t) for t in texts])
    D = model.encode([texts[i] for i in order], batch_size=args.batch, normalize_embeddings=True,
                     show_progress_bar=True, convert_to_numpy=True)
    out = np.empty_like(D)
    out[order] = D
    np.save(RUNS / "qwen3_doc_emb.npy", out.astype(np.float16))
    print("saved", out.shape)


def pool(args):
    import bm25s
    import Stemmer
    import torch
    from sentence_transformers import SentenceTransformer
    C = jl(REAL / "corpus.jsonl")
    ids = [d["_id"] for d in C]
    pos = {d: i for i, d in enumerate(ids)}
    D = np.load(RUNS / "qwen3_doc_emb.npy").astype(np.float32)
    queries = jl(SYN / "queries.jsonl")
    full = qrels(SYN / "qrels.tsv")
    dev = device()
    model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device=dev,
                                model_kwargs={"torch_dtype": torch.float16 if dev != "cpu" else torch.float32})
    Qe = model.encode([q["text"] for q in queries], prompt_name="query", normalize_embeddings=True)
    stem = Stemmer.Stemmer("english")
    bm = bm25s.BM25()
    bm.index(bm25s.tokenize([d["text"] for d in C], stopwords="en", stemmer=stem, show_progress=False),
             show_progress=False)
    rows, covered, total = [], 0, 0
    for q, e in zip(queries, Qe):
        if q["_id"] not in full:
            continue
        seed = full[q["_id"]][0]
        s = pos[seed]
        lists = [np.argsort(-(D @ e))[:31], np.argsort(-(D @ D[s]))[:31]]
        toks = bm25s.tokenize([C[s]["text"]], stopwords="en", stemmer=stem, show_progress=False, return_ids=False)[0]
        lists.append(np.argsort(-bm.get_scores(toks))[:31])
        P = list(dict.fromkeys(ids[i] for l in lists for i in l if i != s))
        gold = set(full[q["_id"]][1:])
        covered += len(gold & set(P))
        total += len(gold)
        rows.append({"qid": q["_id"], "seed": seed, "pool": P})
    with open(SYN / "pooled_rebuilt.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} queries, mean pool {np.mean([len(r['pool']) for r in rows]):.1f}; "
          f"rebuilt pool covers {covered}/{total} = {covered / total:.1%} of committed non-seed positives")


def split(queries, impl):
    """qac_sim.setup(): queries with implicit gold, sorted by id, permuted with seed 0, halved."""
    items = sorted(q["_id"] for q in queries if impl.get(q["_id"]))
    perm = np.random.default_rng(SEED).permutation(len(items))
    half = len(items) // 2
    return [items[i] for i in sorted(perm[:half])], [items[i] for i in sorted(perm[half:])]


def pairs(args):
    OUT.mkdir(exist_ok=True)
    C = jl(REAL / "corpus.jsonl")
    ids = [d["_id"] for d in C]
    text = {d["_id"]: " ".join(d["text"].split())[:2500] for d in C}  # as archive/src/qwen_rerank.py run()
    queries = jl(SYN / "queries.jsonl")
    qtext = {q["_id"]: q["text"] for q in queries}
    impl, full = qrels(SYN / "qrels_impl.tsv"), qrels(SYN / "qrels.tsv")
    pooled = {r["qid"]: r for r in jl(SYN / "pooled_rebuilt.jsonl")}
    tune, ev = split(queries, impl)
    json.dump({"tune": tune, "eval": ev}, open(OUT / "split.json", "w"), indent=0)
    for name, qids in (("tune", tune), ("eval", ev)):
        rows, kinds = [], Counter()
        for q in qids:
            rng = random.Random(f"{SEED}-{q}")
            P = set(impl[q])
            E = set(full.get(q, [])) - P
            J = set(pooled[q]["pool"]) | {pooled[q]["seed"]} if q in pooled else set()
            J -= P | E
            R = set()
            while len(R) < args.random:
                d = rng.choice(ids)
                if d not in P | E | J:
                    R.add(d)
            for kind, docs, y in (("pos", P, 1), ("explicit", E, 0), ("judged", J, 0), ("random", R, 0)):
                for d in sorted(docs):
                    rows.append({"qid": q, "query": qtext[q], "doc_id": d, "doc": text[d], "label": y, "kind": kind})
                    kinds[kind] += 1
        random.Random(SEED).shuffle(rows)
        with open(OUT / f"pairs_{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"{name}: {len(qids)} queries, {len(rows)} pairs, {dict(kinds)}")
    shared = {r for q in tune for r in impl[q]} & {r for q in ev for r in impl[q]}
    print(f"positive tweets shared between tune and eval queries: {len(shared)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["embed", "pool", "pairs"])
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--random", type=int, default=10, help="random negatives per query")
    a = ap.parse_args()
    {"embed": embed, "pool": pool, "pairs": pairs}[a.cmd](a)
