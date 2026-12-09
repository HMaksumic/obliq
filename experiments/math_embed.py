"""Extra Math Meta-Program embedding spaces for attribute_encoding.py: does any space make Rocchio work on Math?

Each variant changes one thing relative to the spaces in runs/sketch_control (dense_sketch_control.py, f1bfccc):
  qwen-solution   Qwen3-0.6B on problem + the dataset's full solution (data/math/final_dataset.json); the query
                  side uses its source problem's solution. PRIVILEGED probe: the corpus ships problems only, and
                  the benchmark's groups were built from solutions, so this is an upper bound on text that states
                  the strategy, not a deployable system
  qwen-insight    Qwen3-0.6B on the first paragraph of the Sonnet sketch only (the "key insight" sentence), i.e.
                  the sketch with the topic-heavy steps removed; problem text where a sketch is missing
  qwen-instruct   Qwen3-0.6B on the problem, with a strategy instruction on both sides (symmetric)
  e5-problem      multilingual-e5-large on the problem ("query: " both sides): a second topical control
  nv-problem      nvidia/llama-nv-embed-reasoning-3b (OBLIQ-IR's base model, no LoRA) on the problem
  nv-sketch       the same on problem + sketch
  obliq-solution  OBLIQ-IR-3B on problem + solution (privileged, as qwen-solution)
Writes runs/math/<variant>_{doc,query}_emb.npy (rows = corpus.jsonl / queries.jsonl), L2-normalized float32.

    .venv-sketch-control/bin/python experiments/math_embed.py qwen-solution qwen-insight ...
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / ".hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer, models

REV = {
    "qwen": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"),
    "obliq": ("DataScience-UIBK/OBLIQ-IR-3B-LoRA", "2913188919cf2acf22d9afbdc43a76be913a251f"),
    "nv": ("nvidia/llama-nv-embed-reasoning-3b", "ca4de70043881020b683a6556ce1d73fa7702345"),
    "e5": ("intfloat/multilingual-e5-large", "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3"),  # cached without refs/main
}
INSTRUCT = ("Instruct: Identify the key idea or proof technique needed to solve this math problem, "
            "regardless of its topic\nQuery: ")
HEAD, TAIL = "Given the following mathematical problem:\n\n", "\n\nFind other mathematical problems"
OUT = ROOT / "runs" / "math"


def rd(p):
    return [json.loads(l) for l in open(p)]


def texts():
    data = ROOT / "data" / "math"
    corpus, queries = rd(data / "corpus.jsonl"), rd(data / "queries.jsonl")
    excl = json.load(open(data / "per_query_excluded_ids.json"))
    sol = {f"{x['competition']}___{x['year']}___{x['problem_id']}": x["solution"]
           for x in json.load(open(data / "final_dataset.json"))}
    sk = {r["_id"]: r["sketch"] for r in rd(ROOT / "archive" / "sketches" / "sketches.jsonl")}
    qsk = {r["_id"]: r["sketch"] for r in rd(ROOT / "archive" / "sketches" / "query_sketches.jsonl")}
    qprob = []
    for q in queries:
        assert q["text"].startswith(HEAD)
        qprob.append(q["text"][len(HEAD): q["text"].rindex(TAIL)])
    dprob = [d["text"] for d in corpus]
    src = [excl[q["_id"]][0] for q in queries]  # the query's own corpus problem
    assert all(len(excl[q["_id"]]) == 1 for q in queries)
    prob_doc = lambda p: f"Problem:\n{p.strip()[:6000]}"  # annotate.doc_text, as in sketch_control
    with_sk = lambda p, s: prob_doc(p) + (f"\n\nSolution sketch:\n{s.strip()}" if s else "")
    with_sol = lambda p, s: prob_doc(p) + f"\n\nSolution:\n{s.strip()[:12000]}"
    insight = lambda s, p: s.strip().split("\n\n")[0] if s else prob_doc(p)
    return {
        "problem": ([prob_doc(p) for p in dprob], [prob_doc(p) for p in qprob]),
        "sketch": ([with_sk(p, sk.get(d["_id"])) for p, d in zip(dprob, corpus)],
                   [with_sk(p, qsk.get(q["_id"])) for p, q in zip(qprob, queries)]),
        "solution": ([with_sol(p, sol[d["_id"]]) for p, d in zip(dprob, corpus)],
                     [with_sol(p, sol[s]) for p, s in zip(qprob, src)]),
        "insight": ([insight(sk.get(d["_id"]), p) for p, d in zip(dprob, corpus)],
                    [insight(qsk.get(q["_id"]), p) for p, q in zip(qprob, queries)]),
    }


VARIANTS = {  # name -> (encoder, text set, doc prefix, query prefix, token cap)
    "qwen-solution": ("qwen", "solution", "", None, 8192),
    "qwen-insight": ("qwen", "insight", "", None, 1024),
    "qwen-instruct": ("qwen", "problem", INSTRUCT, INSTRUCT, 8192),
    "e5-problem": ("e5", "problem", "query: ", "query: ", 512),
    "nv-problem": ("nv", "problem", "passage: ", "query: ", 8192),
    "nv-sketch": ("nv", "sketch", "passage: ", "query: ", 8192),
    "obliq-solution": ("obliq", "solution", "passage: ", "query: ", 8192),
}


def snap(key):
    name, rev = REV[key]
    if key == "e5":  # cached in the default HF cache, not the repo's .hf
        return snapshot_download(name, revision=rev, cache_dir=Path.home() / ".cache" / "huggingface" / "hub")
    return snapshot_download(name, revision=rev)


def encoder(key):
    if key in ("qwen", "e5"):
        enc = SentenceTransformer(snap(key), device="mps", model_kwargs={"torch_dtype": torch.float16})
        return enc, (enc.prompts["query"] if key == "qwen" else None)
    t = models.Transformer(snap("nv"), max_seq_length=8192,
                           model_args={"torch_dtype": torch.float16, "trust_remote_code": True,
                                       "attn_implementation": "sdpa"},
                           tokenizer_args={"trust_remote_code": True}, config_args={"trust_remote_code": True})
    if key == "obliq":
        t.auto_model.load_adapter(snap("obliq"))  # unmerged, as in dense_sketch_control.py
    enc = SentenceTransformer(modules=[t, models.Pooling(t.get_word_embedding_dimension(), pooling_mode="mean"),
                                       models.Normalize()], device="mps")
    return enc, None


def encode(enc, xs, cap, label, budget=12000):
    """Length-sorted batches capped at ~budget tokens, so long solutions don't exhaust MPS memory."""
    enc.max_seq_length = cap
    lens = np.array([min(cap, len(t)) for t in enc.tokenizer(xs, truncation=False)["input_ids"]])
    order = np.argsort(lens)
    out = np.zeros((len(xs), enc.get_sentence_embedding_dimension()), np.float32)
    i, t0 = 0, time.time()
    while i < len(xs):
        bs = max(1, min(64, budget // max(1, lens[order[min(len(xs) - 1, i + 63)]])))
        idx = order[i:i + bs]
        out[idx] = enc.encode([xs[j] for j in idx], batch_size=len(idx), normalize_embeddings=True,
                              convert_to_numpy=True)
        i += len(idx)
        if time.time() - t0 > 60 or i == len(xs):
            print(f"   {label}: {i}/{len(xs)} ({i / (time.time() - t0):.1f}/s)", flush=True)
            t0 = time.time() if i < len(xs) else t0
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    assert np.isfinite(out).all()
    return out


def main(names):
    T = texts()
    OUT.mkdir(parents=True, exist_ok=True)
    by_enc = {}
    for n in names:
        by_enc.setdefault(VARIANTS[n][0], []).append(n)
    for key, ns in by_enc.items():
        todo = [n for n in ns if not (OUT / f"{n}_query_emb.npy").exists()]
        if not todo:
            continue
        enc, qprompt = encoder(key)
        enc.eval()
        for n in todo:
            _, ts, dp, qp, cap = VARIANTS[n]
            docs, qs = T[ts]
            qp = qprompt if qp is None else qp
            D = encode(enc, [dp + t for t in docs], cap, f"{n} docs")
            Q = encode(enc, [qp + t for t in qs], cap, f"{n} queries")
            np.save(OUT / f"{n}_doc_emb.npy", D)
            np.save(OUT / f"{n}_query_emb.npy", Q)
            print(f"{n}: saved {D.shape} {Q.shape}", flush=True)
        del enc
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1:] or list(VARIANTS))
