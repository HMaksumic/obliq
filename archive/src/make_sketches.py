"""Write a short solution sketch for every corpus problem via the Message Batches API.

    python make_sketches.py submit [--limit N]   # create the batch, save its id
    python make_sketches.py status
    python make_sketches.py collect              # write sketches/sketches.jsonl
"""
import argparse
import json
from pathlib import Path

try:  # the prompt is also imported by qwen_sketch.py, whose GPU env has no anthropic package
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
except ImportError:
    anthropic = None

from common import TASK, load

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "sketches"
OUT.mkdir(exist_ok=True)
STATE = OUT / "batch.json"
MODEL = "claude-sonnet-5-5"

PROMPT = """Write a short solution sketch for the math problem below, for a reader who wants to know how it is solved rather than check every detail.

In 120 to 250 words:
1. Start with one sentence naming the key insight, the idea that cracks the problem.
2. Then give the main steps of the argument in order, naming each technique used (for example: extremal principle, double counting, invariant, induction on n, generating function, compactness, pigeonhole, a substitution, a symmetry).

Skip routine computation. If you are unsure of the full solution, describe the most likely approach and say where you are unsure. Write the sketch only, with no heading or preamble.

Problem:
{problem}"""


def submit(limit):
    corpus, _, _ = load()
    docs = corpus[:limit] if limit else corpus
    ids = {f"d{i:05d}": d["_id"] for i, d in enumerate(docs)}
    reqs = [
        Request(custom_id=cid, params=MessageCreateParamsNonStreaming(
            model=MODEL,
            max_tokens=8000,
            output_config={"effort": "medium"},
            messages=[{"role": "user", "content": PROMPT.format(problem=d["text"].strip())}],
        ))
        for cid, d in zip(ids, docs)
    ]
    batch = anthropic.Anthropic().messages.batches.create(requests=reqs)
    json.dump({"batch_id": batch.id, "ids": ids}, open(STATE, "w"))
    print(f"submitted {len(reqs)} requests as {batch.id}")


def status():
    st = json.load(open(STATE))
    b = anthropic.Anthropic().messages.batches.retrieve(st["batch_id"])
    print(b.processing_status, b.request_counts)


def collect():
    st = json.load(open(STATE))
    client = anthropic.Anthropic()
    out, bad, tin, tout = {}, [], 0, 0
    for r in client.messages.batches.results(st["batch_id"]):
        doc_id = st["ids"][r.custom_id]
        if r.result.type != "succeeded":
            bad.append((doc_id, r.result.type))
            continue
        msg = r.result.message
        tin += msg.usage.input_tokens
        tout += msg.usage.output_tokens
        text = next((b.text for b in msg.content if b.type == "text"), "").strip()
        if msg.stop_reason != "end_turn" or not text:
            bad.append((doc_id, msg.stop_reason))
            continue
        out[doc_id] = text
    with open(OUT / "sketches.jsonl", "w") as f:
        for doc_id, text in out.items():
            f.write(json.dumps({"_id": doc_id, "sketch": text}) + "\n")
    json.dump(bad, open(OUT / "failed.json", "w"), indent=1)
    # Batch pricing is half of Sonnet 5.5's $2 / $10 per MTok.
    print(f"{len(out)} sketches, {len(bad)} failed; {tin:,} in / {tout:,} out tokens "
          f"(~${(tin * 2e-6 + tout * 10e-6) / 2:.2f})")


def queries():
    """Online path: sketch each query's problem with direct calls (same prompt and params)."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    from common import query_docs

    client = anthropic.Anthropic(max_retries=5)

    def one(d):
        t = time.time()
        m = client.messages.create(
            model=MODEL, max_tokens=8000, output_config={"effort": "medium"},
            messages=[{"role": "user", "content": PROMPT.format(problem=d["text"].strip())}])
        text = next((b.text for b in m.content if b.type == "text"), "").strip()
        ok = m.stop_reason == "end_turn" and text
        return d["_id"], text if ok else "", m.usage, time.time() - t

    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(one, query_docs()))
    name = "query_sketches.jsonl" if TASK == "math" else f"query_sketches_{TASK}.jsonl"
    if TASK == "math" and (OUT / name).exists():
        raise SystemExit("query_sketches.jsonl already holds the real queries' sketches; not overwriting")
    with open(OUT / name, "w") as f:
        for qid, text, _, secs in res:
            if text:
                f.write(json.dumps({"_id": qid, "sketch": text, "seconds": secs}) + "\n")
    tin = sum(r[2].input_tokens for r in res)
    tout = sum(r[2].output_tokens for r in res)
    lat = sorted(r[3] for r in res)
    print(f"{sum(bool(r[1]) for r in res)}/{len(res)} query sketches; {tin:,} in / {tout:,} out "
          f"(~${tin * 2e-6 + tout * 10e-6:.2f}); latency p50={lat[len(lat) // 2]:.1f}s "
          f"p95={lat[int(.95 * len(lat))]:.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["submit", "status", "collect", "queries"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    {"submit": lambda: submit(args.limit), "status": status, "collect": collect,
     "queries": queries}[args.cmd]()
