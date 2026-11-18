"""Representations for the query-as-classifier simulation (qac_sim.py), on Apple MPS or CUDA.

Mirrors the repo's encoders exactly, apart from the device:
  luar  LUAR-MUD as in style_enc.py (each snippet is one episode of length 1, max_length 512, L2-normalized)
  qwen  Qwen3-Embedding-0.6B as in baselines.py (queries use prompt_name="query", normalized)
Writes runs/<task>/{luar,qwen3}_{doc,query}_emb.npy.

    OBLIQ_TASK=writing_synth2 python qac_embed.py luar
    OBLIQ_TASK=twitter_synth2 python qac_embed.py qwen
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
TASK = os.environ.get("OBLIQ_TASK", "writing_synth2")
DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def texts():
    C = [json.loads(l)["text"] for l in open(ROOT / "data" / TASK / "corpus.jsonl")]
    Q = [json.loads(l)["text"] for l in open(ROOT / "data" / TASK / "queries.jsonl")]
    return C, Q


_MPS_TYPES = {"torch.mps.FloatTensor": torch.float32, "torch.mps.HalfTensor": torch.float16,
              "torch.mps.BFloat16Tensor": torch.bfloat16}
_tensor_type = torch.Tensor.type


def _type(self, dtype=None, non_blocking=False, **kw):
    """LUAR-MUD's remote code does x.type(y.type()); on MPS y.type() is 'torch.mps.FloatTensor', which
    Tensor.type cannot parse. Map exactly those strings to the dtype (what the CUDA path does)."""
    if isinstance(dtype, str) and dtype in _MPS_TYPES:
        return self.to(_MPS_TYPES[dtype])
    return _tensor_type(self) if dtype is None else _tensor_type(self, dtype, non_blocking, **kw)


@torch.inference_mode()
def luar(T, bs=32):
    from transformers import AutoModel, AutoTokenizer
    if DEV == "mps":
        torch.Tensor.type = _type
    tok = AutoTokenizer.from_pretrained("rrivera1849/LUAR-MUD", trust_remote_code=True)
    model = AutoModel.from_pretrained("rrivera1849/LUAR-MUD", trust_remote_code=True).to(DEV).eval()
    out = []
    for i in range(0, len(T), bs):
        x = tok(T[i: i + bs], max_length=512, padding="max_length", truncation=True, return_tensors="pt")
        x = {k: v.reshape(len(T[i: i + bs]), 1, -1).to(DEV) for k, v in x.items()}
        out.append(model(**x).float().cpu().numpy())
    E = np.concatenate(out)
    return E / np.linalg.norm(E, axis=1, keepdims=True)


QWEN_REV = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"  # the revision runs/sketch_control/model_paths.json records


def qwen(C, Q):
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer
    path = snapshot_download("Qwen/Qwen3-Embedding-0.6B", revision=QWEN_REV)
    model = SentenceTransformer(path, device=DEV, model_kwargs={"torch_dtype": torch.float32})
    D = model.encode(C, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    E = model.encode(Q, prompt_name="query", batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    return D, E


if __name__ == "__main__":
    which = sys.argv[1]
    C, Q = texts()
    runs = ROOT / "runs" / TASK
    runs.mkdir(parents=True, exist_ok=True)
    t = time.time()
    if which == "luar":
        name, (D, E) = "luar", (luar(C), luar(Q))
    elif which == "qwen":
        name, (D, E) = "qwen3", qwen(C, Q)
    else:
        sys.exit(f"unknown encoder {which}")
    assert np.isfinite(D).all() and np.isfinite(E).all()
    np.save(runs / f"{name}_doc_emb.npy", D.astype(np.float32))
    np.save(runs / f"{name}_query_emb.npy", E.astype(np.float32))
    print(f"{TASK} {name}: docs {D.shape}, queries {E.shape}, {time.time() - t:.0f}s on {DEV}", flush=True)
