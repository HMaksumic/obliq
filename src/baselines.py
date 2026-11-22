"""BM25 and Qwen3-Embedding-0.6B baselines (gold qrels, plus pooled qrels when the task ships them).

    OBLIQ_TASK=writing python baselines.py              # BM25 + dense
    OBLIQ_TASK=writing python baselines.py --no-dense   # BM25 only
"""
import json
import sys
import bm25s
import numpy as np
import Stemmer

from common import DATA, evaluate, load, rank, runs_dir

OUT = runs_dir()
OUT.mkdir(parents=True, exist_ok=True)

corpus, queries, excluded = load()
doc_ids = [d["_id"] for d in corpus]
texts = [d["text"] for d in corpus]
qtexts = [q["text"] for q in queries]


def report(name, scores):
    run = {q["_id"]: rank(scores[i], doc_ids, excluded.get(q["_id"], [])) for i, q in enumerate(queries)}
    json.dump(run, open(OUT / f"{name}.json", "w"))
    np.save(OUT / f"{name}_scores.npy", scores.astype(np.float32))
    g = evaluate(run)
    pool = ""
    if (DATA / "qrels_pool.tsv").exists():  # Writing ships gold qrels only
        p = evaluate(run, "qrels_pool.tsv")
        pool = f" | pool ndcg@10={p['ndcg@10']:.3f} R@100={p['recall@100']:.3f}"
    print(f"{name:12s} gold ndcg@10={g['ndcg@10']:.3f} R@100={g['recall@100']:.3f}{pool} (n={g['n']})", flush=True)


# BM25
stemmer = Stemmer.Stemmer("english")
retriever = bm25s.BM25()
retriever.index(bm25s.tokenize(texts, stopwords="en", stemmer=stemmer, show_progress=False), show_progress=False)
qtok = bm25s.tokenize(qtexts, stopwords="en", stemmer=stemmer, show_progress=False, return_ids=False)
bm = np.stack([retriever.get_scores(t) for t in qtok])
report("bm25", bm)

# Qwen3-Embedding-0.6B (fp16 on CUDA, as run on V100s, which have no bf16; fp32 elsewhere)
if "--no-dense" not in sys.argv:
    import torch
    from sentence_transformers import SentenceTransformer

    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device=dev,
                                model_kwargs={"torch_dtype": torch.float16 if dev == "cuda" else torch.float32})
    D = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    Q = model.encode(qtexts, prompt_name="query", batch_size=32, normalize_embeddings=True)
    np.save(OUT / "qwen3_doc_emb.npy", D)
    np.save(OUT / "qwen3_query_emb.npy", Q)
    report("qwen3-0.6b", Q @ D.T)
