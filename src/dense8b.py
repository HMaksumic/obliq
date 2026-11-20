"""Stronger dense baseline: Qwen3-Embedding-8B (fp16), same query prompt as the 0.6B run."""
import json
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from common import evaluate, load, rank

OUT = Path(__file__).resolve().parent.parent / "runs"

corpus, queries, excluded = load()
doc_ids = [d["_id"] for d in corpus]
texts = [d["text"] for d in corpus]
qtexts = [q["text"] for q in queries]

model = SentenceTransformer("Qwen/Qwen3-Embedding-8B", device="cuda",
                            model_kwargs={"torch_dtype": torch.float16})
model.max_seq_length = 2048
D = model.encode(texts, batch_size=8, normalize_embeddings=True, show_progress_bar=True)
Q = model.encode(qtexts, prompt_name="query", batch_size=8, normalize_embeddings=True)
S = (Q @ D.T).astype(np.float32)
np.save(OUT / "qwen3-8b-emb_scores.npy", S)
run = {q["_id"]: rank(S[i], doc_ids, excluded.get(q["_id"], [])) for i, q in enumerate(queries)}
json.dump(run, open(OUT / "qwen3-8b-emb.json", "w"))
g, p = evaluate(run), evaluate(run, "qrels_pool.tsv")
print(f"qwen3-8b-emb gold ndcg@10={g['ndcg@10']:.3f} R@100={g['recall@100']:.3f} | "
      f"pool ndcg@10={p['ndcg@10']:.3f} R@100={p['recall@100']:.3f} (n={g['n']})", flush=True)
