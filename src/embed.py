"""Authorship encoders for Writing-Style, on CUDA, Apple MPS or CPU.

  luar   LUAR-MUD (Rivera-Soto et al., 2021), the frozen authorship encoder OBLIQ-IR distills from. The first
         stage of both frozen systems and the representation the feedback loop updates in.
  style  Style-Embedding (Wegmann et al., 2022), kept as a baseline.

Each snippet is one LUAR "episode" of length 1 (max_length 512); rows are L2-normalized. For each encoder
this writes, to runs/<task>/:
  <name>_doc_emb.npy, <name>_query_emb.npy   used by the feedback loop (qac_sim.py, qac_live.py)
  <name>_scores.npy                          query x doc cosine, used by the listwise run (writing_big.py)

    OBLIQ_TASK=writing_synth2 python embed.py luar style
    OBLIQ_TASK=writing python embed.py luar --out /tmp/check    # write elsewhere, e.g. to compare runs
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from common import TASK, load, runs_dir

DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
LUAR = "rrivera1849/LUAR-MUD"
# LUAR-MUD runs model code from the Hub (trust_remote_code), so weights and code are pinned to the revision
# every committed result used; it reproduces runs/writing_synth2/luar_*_emb.npy bit for bit on MPS.
LUAR_REV = "f1db50251805ed69b43cf4f72ea2f0e231f36a1c"
STYLE = "AnnaWegmann/Style-Embedding"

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
def luar(texts, bs=32):
    from transformers import AutoModel, AutoTokenizer
    if DEV == "mps":
        torch.Tensor.type = _type
    tok = AutoTokenizer.from_pretrained(LUAR, revision=LUAR_REV, trust_remote_code=True)
    model = AutoModel.from_pretrained(LUAR, revision=LUAR_REV, trust_remote_code=True).to(DEV).eval()
    out = []
    for i in range(0, len(texts), bs):
        chunk = texts[i: i + bs]
        x = tok(chunk, max_length=512, padding="max_length", truncation=True, return_tensors="pt")
        x = {k: v.reshape(len(chunk), 1, -1).to(DEV) for k, v in x.items()}
        out.append(model(**x).float().cpu().numpy())
    E = np.concatenate(out)
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def style(texts):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(STYLE, device=DEV)
    return m.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)


def qwen3(texts):
    """Qwen3-Embedding-0.6B, a general-purpose (topical) embedder, for the embedding ablation. Symmetric: docs and
    queries are encoded the same way, with no instruction prompt, since the feedback loop adds doc vectors to the
    query vector. Truncated at 512 tokens like LUAR. (baselines.py's 0.044 used the query prompt and no cap.)"""
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device=DEV,
                            model_kwargs={"torch_dtype": torch.float16 if DEV == "cuda" else torch.float32})
    m.max_seq_length = 512
    order = np.argsort([len(t) for t in texts])  # length-sorted batches: less padding
    E = m.encode([texts[i] for i in order], batch_size=16, normalize_embeddings=True, show_progress_bar=False)
    out = np.empty_like(E)
    out[order] = E
    return out


ENCODERS = {"luar": luar, "style": style, "qwen3": qwen3}


def main(a):
    corpus, queries, _ = load()
    C, Q = [d["text"] for d in corpus], [q["text"] for q in queries]
    out = Path(a.out) if a.out else runs_dir()
    out.mkdir(parents=True, exist_ok=True)
    for name in a.encoders:
        t = time.time()
        D, E = ENCODERS[name](C), ENCODERS[name](Q)
        assert np.isfinite(D).all() and np.isfinite(E).all()
        D, E = D.astype(np.float32), E.astype(np.float32)
        np.save(out / f"{name}_doc_emb.npy", D)
        np.save(out / f"{name}_query_emb.npy", E)
        np.save(out / f"{name}_scores.npy", E @ D.T)
        print(f"{TASK} {name}: docs {D.shape}, queries {E.shape}, {time.time() - t:.0f}s on {DEV} -> {out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("encoders", nargs="*", default=["luar"], choices=sorted(ENCODERS))
    ap.add_argument("--out", help="output folder (default runs/<task>/)")
    main(ap.parse_args())
