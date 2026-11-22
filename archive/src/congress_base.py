"""Congress baselines over the 213,650 passages, with corpus-side work done once and shared by the real
task and its synthetic tuning set (same corpus).

    python congress_base.py embed --shard i --nshards 5     # GPU, one process per shard
    python congress_base.py merge
    OBLIQ_TASK=congress python congress_base.py score         # BM25 + dense scores for that task's queries
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "congress"
EMB = ROOT / "runs" / "congress" / "qwen3_doc_emb.npy"


def corpus_texts():
    return [json.loads(l)["text"] for l in open(SRC / "corpus.jsonl")]


def model():
    import torch
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cuda", model_kwargs={"torch_dtype": torch.float16})
    m.max_seq_length = 1024
    return m


def embed(args):
    T = corpus_texts()[args.shard::args.nshards]
    E = model().encode(T, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    np.save(EMB.with_name(f"qwen3_doc_emb_s{args.shard}of{args.nshards}.npy"), E.astype(np.float16))
    print("shard", args.shard, E.shape, flush=True)


def merge(args):
    parts = sorted(EMB.parent.glob("qwen3_doc_emb_s*of*.npy"))
    n = int(parts[0].stem.split("of")[1])
    P = [np.load(EMB.with_name(f"qwen3_doc_emb_s{i}of{n}.npy")) for i in range(n)]
    E = np.zeros((sum(len(p) for p in P), P[0].shape[1]), np.float16)
    for i, p in enumerate(P):
        E[i::n] = p
    np.save(EMB, E)
    print("merged", E.shape)


def score(args):
    import bm25s
    import Stemmer
    from common import TASK, evaluate, load
    from score import run_of
    corpus, queries, ex = load()
    ids = [d["_id"] for d in corpus]
    runs = ROOT / "runs" / TASK
    runs.mkdir(exist_ok=True)
    qtexts = [q["text"] for q in queries]
    Q = model().encode(qtexts, prompt_name="query", normalize_embeddings=True)
    D = np.load(EMB).astype(np.float32)
    dense = (Q @ D.T).astype(np.float32)
    np.save(runs / "qwen3-0.6b_scores.npy", dense)
    stem = Stemmer.Stemmer("english")
    bm = bm25s.BM25()
    bm.index(bm25s.tokenize([d["text"] for d in corpus], stopwords="en", stemmer=stem, show_progress=False),
             show_progress=False)
    qt = bm25s.tokenize(qtexts, stopwords="en", stemmer=stem, show_progress=False, return_ids=False)
    B = np.stack([bm.get_scores(t) for t in qt]).astype(np.float32)
    np.save(runs / "bm25_scores.npy", B)
    for name, S in (("bm25", B), ("qwen3-0.6b", dense)):
        e = evaluate(run_of(S, queries, ids, ex))
        print(f"{TASK} {name:12s} nDCG@10 {e['ndcg@10']:.3f}  R@100 {e['recall@100']:.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["embed", "merge", "score"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=5)
    a = ap.parse_args()
    {"embed": embed, "merge": merge, "score": score}[a.cmd](a)
