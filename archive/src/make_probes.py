"""Checklist item 2: build a probe bank of yes/no questions about abstract proof moves.

Samples 300 corpus problems (never the benchmark queries or their source problems), asks
Claude for candidate probes in batches, then dedupes and clusters to K probes.

    python make_probes.py --dry-run      # print one prompt, no API calls
    python make_probes.py                # generate candidates + build bank
"""
import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from common import load

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "probes"
OUT.mkdir(exist_ok=True)
MODEL = "claude-opus-5-5"

PROMPT = """Below are {n} competition and qualifying-exam math problems.

I am building a retrieval index where every problem is described by its answers to a fixed bank of yes/no questions ("probes"). A small model will later read each problem together with a short solution sketch and answer every probe. Retrieval should find problems that share the same core insight, the "aha" that cracks them, even when they come from different areas and use different vocabulary.

Write {k} probes about the abstract reasoning moves that solutions to problems like these rely on. Good probes name a transferable technique or structural insight, for example:
- "Does the solution consider an extremal element (largest, smallest, first, last) and derive a contradiction or construction from it?"
- "Does the key step reinterpret a sum by counting the same set of objects in two different ways?"
- "Does the argument find a quantity that stays invariant (or changes monotonically) under the allowed operations?"

Rules:
- Ask about the method or insight, not the topic. Do not write "Is this about triangles?" or "Does it involve primes?".
- Each probe must be one self-contained yes/no question that someone could answer from the problem plus a solution sketch.
- Make probes specific enough to split problems. A probe that would be "yes" for most problems is useless, and so is one that would be "yes" for almost none.
- Cover a wide range: proof strategies, constructions, reductions and reformulations, symmetry, extremal and probabilistic methods, induction variants, analytic and algebraic tricks, counting moves.
- Do not copy the problems or mention them.

Problems:
{problems}"""

SCHEMA = {
    "type": "object",
    "properties": {"probes": {"type": "array", "items": {"type": "string"}}},
    "required": ["probes"],
    "additionalProperties": False,
}


def sample_problems(n, seed):
    corpus, _, excluded = load()
    # Keep query source problems out of probe generation to avoid leakage.
    banned = {d for ids in excluded.values() for d in ids}
    pool = [d for d in corpus if d["_id"] not in banned]
    random.Random(seed).shuffle(pool)
    return pool[:n]


def build_prompt(batch, k):
    probs = "\n\n".join(f"[{i + 1}] {d['text'].strip()[:2500]}" for i, d in enumerate(batch))
    return PROMPT.format(n=len(batch), k=k, problems=probs)


def generate(prompt):
    import anthropic

    client = anthropic.Anthropic(max_retries=5)
    resp = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        output_config={"effort": "high", "format": {"type": "json_schema", "schema": SCHEMA}},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": prompt}],
    )
    if resp.stop_reason != "end_turn":
        print(f"warning: stop_reason={resp.stop_reason} ({resp._request_id})", flush=True)
        return [], resp.usage
    text = next(b.text for b in resp.content if b.type == "text")
    return json.loads(text)["probes"], resp.usage


def build_bank(cands, k, dup_thresh=0.9):
    """Greedy near-duplicate removal, then k-means and keep the probe nearest each centroid."""
    import torch
    from sentence_transformers import SentenceTransformer
    from sklearn.cluster import KMeans

    model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cuda",
                                model_kwargs={"torch_dtype": torch.float16})
    E = model.encode(cands, batch_size=64, normalize_embeddings=True)
    keep = []
    for i in range(len(cands)):
        if not keep or (E[keep] @ E[i]).max() < dup_thresh:
            keep.append(i)
    print(f"{len(cands)} candidates -> {len(keep)} after dedupe (cos<{dup_thresh})")
    if len(keep) <= k:
        return [cands[i] for i in keep]
    X = E[keep]
    km = KMeans(n_clusters=k, n_init=4, random_state=0).fit(X)
    bank = []
    for c in range(k):
        members = np.where(km.labels_ == c)[0]
        best = members[(X[members] @ km.cluster_centers_[c]).argmax()]
        bank.append(cands[keep[best]])
    return bank


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-problems", type=int, default=300)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--per-batch", type=int, default=60)
    ap.add_argument("--k", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    probs = sample_problems(args.n_problems, args.seed)
    batches = [probs[i:i + args.batch] for i in range(0, len(probs), args.batch)]
    prompts = [build_prompt(b, args.per_batch) for b in batches]
    if args.dry_run:
        print(prompts[0][:3000])
        print(f"\n{len(prompts)} calls; ~{sum(len(p) for p in prompts) // 4:,} input tokens total")
        raise SystemExit

    cand_path = OUT / "candidates.json"
    if cand_path.exists():
        cands = json.load(open(cand_path))
        print(f"reusing {len(cands)} candidates from {cand_path}")
    else:
        with ThreadPoolExecutor(8) as ex:
            results = list(ex.map(generate, prompts))
        cands = [p.strip() for ps, _ in results for p in ps if p.strip()]
        tin = sum(u.input_tokens for _, u in results)
        tout = sum(u.output_tokens for _, u in results)
        print(f"{len(cands)} candidates; {tin:,} in / {tout:,} out tokens "
              f"(~${tin * 4e-6 + tout * 20e-6:.2f})")
        json.dump(cands, open(cand_path, "w"), indent=1)
        json.dump([p["_id"] for p in probs], open(OUT / "sampled_ids.json", "w"))

    bank = build_bank(cands, args.k)
    json.dump(bank, open(OUT / f"bank_k{len(bank)}.json", "w"), indent=1)
    print(f"wrote {len(bank)} probes to {OUT}/bank_k{len(bank)}.json")
