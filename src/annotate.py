"""Checklist item 3: answer every probe for every document with a local model in vLLM.

The document (problem + optional sketch) is the shared prompt prefix, so vLLM's prefix cache
computes it once and each probe adds ~30 tokens. p(yes) comes from one forward pass:
softmax over the Yes/No logprobs of the first generated token.

    python annotate.py --shard 0 --nshards 5 [--limit 20] [--no-sketch]
    python annotate.py --merge --nshards 5
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "math"

SYSTEM = "You answer yes/no questions about how math problems are solved. Reply with exactly one word: Yes or No."


def doc_text(doc, sketch):
    t = f"Problem:\n{doc['text'].strip()[:6000]}"
    if sketch:
        t += f"\n\nSolution sketch:\n{sketch.strip()}"
    return t


def main(args):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    corpus = [json.loads(l) for l in open(DATA / "corpus.jsonl")]
    probes = json.load(open(ROOT / "probes" / args.bank))
    sketches = {}
    if not args.no_sketch:
        for l in open(ROOT / "sketches" / "sketches.jsonl"):
            r = json.loads(l)
            sketches[r["_id"]] = r["sketch"]
    docs = corpus[: args.limit] if args.limit else corpus
    idx = list(range(args.shard, len(docs), args.nshards))

    tok = AutoTokenizer.from_pretrained(args.model)
    yes_ids = {tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", " Yes", "yes")}
    no_ids = {tok.encode(w, add_special_tokens=False)[0] for w in ("No", " No", "no")}

    def prompt(doc, probe):
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"{doc_text(doc, sketches.get(doc['_id']))}\n\nQuestion: {probe}"}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)

    llm = LLM(model=args.model, dtype="half", enable_prefix_caching=True,
              max_model_len=args.max_len, gpu_memory_utilization=0.85, seed=0)
    sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)

    P = np.full((len(idx), len(probes)), np.nan, dtype=np.float32)
    missing, t0 = 0, time.time()
    # Submit a chunk of documents at a time; each document's probes are contiguous so
    # they hit the warm prefix cache.
    for c in range(0, len(idx), args.docs_per_step):
        chunk = idx[c: c + args.docs_per_step]
        prompts = [prompt(docs[i], p) for i in chunk for p in probes]
        outs = llm.generate(prompts, sp, use_tqdm=False)
        for n, o in enumerate(outs):
            lp = o.outputs[0].logprobs[0]
            y = sum(math.exp(v.logprob) for k, v in lp.items() if k in yes_ids)
            no = sum(math.exp(v.logprob) for k, v in lp.items() if k in no_ids)
            if y + no == 0:
                missing += 1
                continue
            P[c + n // len(probes), n % len(probes)] = y / (y + no)
        done = c + len(chunk)
        rate = done * len(probes) / (time.time() - t0)
        print(f"shard {args.shard}: {done}/{len(idx)} docs, {rate:.0f} probe-evals/s, "
              f"missing={missing}", flush=True)

    tag = f"{args.tag}_s{args.shard}of{args.nshards}"
    out = ROOT / "annotations"
    out.mkdir(exist_ok=True)
    np.save(out / f"{tag}.npy", P)
    json.dump({"doc_idx": idx, "seconds": time.time() - t0, "missing": missing,
               "model": args.model, "sketch": not args.no_sketch},
              open(out / f"{tag}.json", "w"))


def merge(args):
    out = ROOT / "annotations"
    n = sum(1 for _ in open(DATA / "corpus.jsonl"))
    full, secs = None, 0.0
    for s in range(args.nshards):
        tag = f"{args.tag}_s{s}of{args.nshards}"
        P = np.load(out / f"{tag}.npy")
        meta = json.load(open(out / f"{tag}.json"))
        if full is None:
            full = np.full((n, P.shape[1]), np.nan, dtype=np.float32)
        full[meta["doc_idx"]] = P
        secs += meta["seconds"]
    np.save(out / f"{args.tag}.npy", full)
    print(f"merged {args.nshards} shards; {np.isnan(full).mean():.2%} missing; "
          f"{secs / 3600:.2f} GPU-hours")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--bank", default="bank_k500.json")
    ap.add_argument("--tag", default="qwen3-8b_sketch")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--docs-per-step", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--no-sketch", action="store_true")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    merge(args) if args.merge else main(args)
