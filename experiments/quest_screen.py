"""QUEST zero-shot screen: does a regular embedder leave headroom, and do gold docs neighbour gold (reach)?

    python experiments/quest_screen.py bm25            # BM25 over the full 325k corpus, all test queries; builds the pool
    python experiments/quest_screen.py embed           # Qwen3-Embedding-0.6B on the pool (MPS)
    python experiments/quest_screen.py report          # metrics on the pool, overall and per template

Pool = 300 sampled test queries' gold + each query's BM25 top 100 over the full corpus + 5,000 random docs. Easier
than the full corpus (dense-only hard negatives are missing), so pool scores are optimistic.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D, OUT = ROOT / "data" / "quest", ROOT / "runs" / "quest"  # D holds QUEST's documents.jsonl and test.jsonl
OUT.mkdir(parents=True, exist_ok=True)
NQ, BM_K, FILL, CAP, SEED, REACH_K = 300, 100, 5000, 512, 0, 3
INSTRUCT = ("Instruct: Given a query asking for a set of entities, retrieve Wikipedia pages of entities that satisfy "
            "every condition in it\nQuery: ")


def load():
    docs = [json.loads(l) for l in open(D / "documents.jsonl")]
    qs = [json.loads(l) for l in open(D / "test.jsonl")]
    t2i = {d["title"]: i for i, d in enumerate(docs)}
    gold = [np.array([t2i[t] for t in q["docs"]]) for q in qs]
    return docs, qs, gold


def doc_text(d, words=400):
    return d["title"] + "\n" + " ".join(d["text"].split()[:words])


def metrics(order, g, k=100):
    """order: ranked doc ids; g: gold ids. nDCG@10, R@100, MRecall@100 (all gold, or 100 of them, in top 100), AP@100."""
    gs = set(g.tolist())
    rel = np.array([o in gs for o in order[:k]], float)
    disc = 1 / np.log2(np.arange(2, 12))
    ndcg = (rel[:10] * disc).sum() / disc[:min(10, len(gs))].sum()
    r = rel.sum() / len(gs)
    mr = float(rel.sum() >= min(k, len(gs)))
    ap = (rel * rel.cumsum() / np.arange(1, k + 1)).sum() / min(k, len(gs))
    return ndcg, r, mr, ap


def bm25():
    import bm25s
    import Stemmer
    docs, qs, gold = load()
    st = Stemmer.Stemmer("english")
    t0 = time.time()
    ret = bm25s.BM25()
    ret.index(bm25s.tokenize([doc_text(d) for d in docs], stopwords="en", stemmer=st, show_progress=False),
              show_progress=False)
    res, _ = ret.retrieve(bm25s.tokenize([q["query"] for q in qs], stopwords="en", stemmer=st, show_progress=False),
                          k=BM_K, show_progress=False)
    m = np.array([metrics(res[i], gold[i]) for i in range(len(qs))])
    print(f"BM25 full corpus ({len(docs)} docs, {len(qs)} test queries, {time.time() - t0:.0f}s): "
          f"nDCG@10 {m[:, 0].mean():.3f}  R@100 {m[:, 1].mean():.3f}  MRecall@100 {m[:, 2].mean():.3f}", flush=True)
    rng = np.random.default_rng(SEED)
    sq = np.sort(rng.choice(len(qs), NQ, replace=False))
    pool = set()
    for i in sq:
        pool |= set(gold[i].tolist()) | set(res[i].tolist())
    pool |= set(rng.choice(len(docs), FILL, replace=False).tolist())
    pool = np.array(sorted(pool))
    np.save(OUT / "pool.npy", pool)
    np.save(OUT / "queries.npy", sq)
    np.save(OUT / "bm25_top.npy", res[sq])
    print(f"pool: {len(pool)} docs for {NQ} queries", flush=True)


def embed():
    import torch
    from sentence_transformers import SentenceTransformer
    docs, qs, _ = load()
    pool, sq = np.load(OUT / "pool.npy"), np.load(OUT / "queries.npy")
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    m = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device=dev, model_kwargs={"torch_dtype": torch.float16})
    m.max_seq_length = CAP
    texts = [doc_text(docs[i]) for i in pool]
    order = np.argsort([len(t) for t in texts])
    E = np.zeros((len(pool), m.get_sentence_embedding_dimension()), np.float32)
    t0, step = time.time(), 2000
    for s in range(0, len(order), step):
        idx = order[s:s + step]
        E[idx] = m.encode([texts[j] for j in idx], batch_size=16, normalize_embeddings=True, convert_to_numpy=True)
        done = s + len(idx)
        print(f"  {done}/{len(pool)} docs, {time.time() - t0:.0f}s", flush=True)
        np.save(OUT / "doc_emb_partial.npy", E)
    np.save(OUT / "doc_emb.npy", E)
    Q = m.encode([INSTRUCT + qs[i]["query"] for i in sq], batch_size=32, normalize_embeddings=True,
                 convert_to_numpy=True)
    np.save(OUT / "q_emb.npy", Q)
    print(f"embed done: {len(pool)} docs, {len(sq)} queries, {time.time() - t0:.0f}s", flush=True)


def report():
    docs, qs, gold = load()
    pool, sq = np.load(OUT / "pool.npy"), np.load(OUT / "queries.npy")
    E, Q, bm = np.load(OUT / "doc_emb.npy"), np.load(OUT / "q_emb.npy"), np.load(OUT / "bm25_top.npy")
    pos = {d: j for j, d in enumerate(pool)}
    C = E - E.mean(0)
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    rows = []
    for b, i in enumerate(sq):
        g = np.array([pos[d] for d in gold[i]])
        dense = np.argsort(-(E @ Q[b]))
        bmp = np.array([pos[d] for d in bm[b]])  # BM25 top 100 over the full corpus, all of which are in the pool
        r = {"t": qs[i]["metadata"]["template"], "ng": len(g), "dense": metrics(dense, g), "bm25": metrics(bmp, g)}
        if len(g) > REACH_K:  # centroid of 3 random gold (centered space); score the rest, the 3 removed
            pick = np.random.default_rng([SEED, int(i), 29]).choice(g, REACH_K, replace=False)
            s = C @ C[pick].mean(0)
            s[pick] = -np.inf
            rest = np.setdiff1d(g, pick)
            r["reach"] = metrics(np.argsort(-s), rest)
            sq_ = E @ Q[b]
            sq_[pick] = -np.inf
            r["dense_rest"] = metrics(np.argsort(-sq_), rest)  # same docs scored from the query alone: fair baseline
        rows.append(r)
    names = ["nDCG@10", "R@100", "MRecall@100", "AP@100"]

    def line(label, key, sel):
        v = np.array([r[key] for r in sel if key in r])
        return f"   {label:<32} n={len(v):<4}" + "  ".join(f"{n} {x:.3f}" for n, x in zip(names, v.mean(0)))

    out = [f"== QUEST zero-shot screen: {NQ} test queries, pool of {len(pool)} docs (gold + BM25 top {BM_K} over the "
           f"full corpus + {FILL} random); Qwen3-Embedding-0.6B, docs = title + first 400 words, cap {CAP} tokens",
           "   pool scores are optimistic: hard negatives only a dense retriever would surface are missing", "",
           "== first stage"]
    out += [line("BM25 (full corpus)", "bm25", rows), line("Qwen3-0.6B (pool)", "dense", rows)]
    out += ["", f"== Rocchio's premise, queries with > {REACH_K} gold: score the remaining gold"]
    out += [line("query alone", "dense_rest", rows), line(f"centroid of {REACH_K} gold (centered)", "reach", rows)]
    out += ["", "== Qwen3-0.6B per template (first stage | reach)"]
    for t in sorted({r["t"] for r in rows}):
        sel = [r for r in rows if r["t"] == t]
        d = np.array([r["dense"] for r in sel]).mean(0)
        rr = np.array([r["reach"] for r in sel if "reach" in r])
        out.append(f"   {t:<30} n={len(sel):<3} nDCG@10 {d[0]:.3f}  MRecall@100 {d[2]:.3f}  R@100 {d[1]:.3f} | "
                   f"reach R@100 {rr.mean(0)[1]:.3f}" if len(rr) else "")
    txt = "\n".join(out)
    print(txt)
    (ROOT / "results" / "quest_screen.txt").write_text(txt + "\n")


if __name__ == "__main__":
    {"bm25": bm25, "embed": embed, "report": report}[sys.argv[1]]()
