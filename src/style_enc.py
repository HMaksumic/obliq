"""Frozen authorship encoders as retrievers for Writing-Style: LUAR-MUD (Rivera-Soto et al., 2021; the
teacher OBLIQ-IR distills from) and Style-Embedding (Wegmann et al., 2022). Each snippet is one
"episode" of length 1. Writes runs/<task>/{luar,style}_scores.npy.

    OBLIQ_TASK=writing_synth2 python style_enc.py
"""
import json
import os
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
TASK = os.environ.get("OBLIQ_TASK", "writing")


def texts():
    C = [json.loads(l)["text"] for l in open(ROOT / "data" / TASK / "corpus.jsonl")]
    Q = [json.loads(l)["text"] for l in open(ROOT / "data" / TASK / "queries.jsonl")]
    return C, Q


@torch.inference_mode()
def luar(T, bs=64):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("rrivera1849/LUAR-MUD", trust_remote_code=True)
    model = AutoModel.from_pretrained("rrivera1849/LUAR-MUD", trust_remote_code=True).cuda().eval()
    out = []
    for i in range(0, len(T), bs):
        x = tok(T[i: i + bs], max_length=512, padding="max_length", truncation=True, return_tensors="pt")
        x = {k: v.reshape(len(T[i: i + bs]), 1, -1).cuda() for k, v in x.items()}
        out.append(model(**x).float().cpu().numpy())
    E = np.concatenate(out)
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def style(T):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("AnnaWegmann/Style-Embedding", device="cuda")
    return m.encode(T, batch_size=64, normalize_embeddings=True, show_progress_bar=False)


if __name__ == "__main__":
    import sys
    C, Q = texts()
    runs = ROOT / "runs" / TASK
    encoders = {"luar": luar, "style": style}  # LUAR-MUD needs trust_remote_code (repo code runs locally)
    for name in sys.argv[1:] or ["style"]:
        f = encoders[name]
        D, E = f(C), f(Q)
        np.save(runs / f"{name}_doc_emb.npy", D)
        np.save(runs / f"{name}_scores.npy", (E @ D.T).astype(np.float32))
        print("saved", name, D.shape, flush=True)
