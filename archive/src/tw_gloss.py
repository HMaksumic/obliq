"""Index-time stance descriptions ("glosses") for every Twitter-Conflict tweet.

The real queries are abstract descriptions of a stance with names paraphrased; tweets are short,
blunt and full of names. Sonnet rewrites each tweet once, at indexing time, as an abstract
description of the stance it takes, so query time is description-to-description matching with
local models only.

    python tw_gloss.py pilot --n 200     # direct calls, prints samples and cost
    python tw_gloss.py submit            # Message Batches over the whole corpus
    python tw_gloss.py collect           # -> taxonomy_twitter/glosses.jsonl
"""
import argparse
import json
import random
import time
from pathlib import Path

import anthropic

ROOT = Path(__file__).resolve().parent.parent
SRC, OUT = ROOT / "data" / "twitter", ROOT / "taxonomy_twitter"
PER_CALL = 25

PROMPT = """Below are tweets from a collection about the 2025-26 military conflict involving Iran, Israel and the United States. For each tweet, describe the stance it takes: the point it makes about the conflict and, where relevant, how it makes it (sarcasm, mockery, insinuation, a rhetorical question, a joke...). Describe what the tweet implies, not just what it literally says.

Rules for each description:
- 20 to 40 words, abstract and general, as if describing the kind of tweet it is ("Implicitly argues that ...", "Sarcastically mocks ...").
- When you mention a person, country, group or place, give its name followed by a short generic description in parentheses, e.g. "Trump (the US president)", "Israel (the US-allied Levantine state)", "the Strait of Hormuz (the Persian Gulf shipping chokepoint)".
- If the tweet takes no stance (neutral news, off-topic, unclear), start with "No stance:" and say in a few words what it reports.

TWEETS
{tweets}

Return a description for every tweet, by number."""

SCHEMA = {"type": "object", "properties": {"items": {"type": "array", "items": {
    "type": "object", "properties": {"id": {"type": "integer"}, "gloss": {"type": "string"}},
    "required": ["id", "gloss"], "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False}


def corpus():
    return [json.loads(l) for l in open(SRC / "corpus.jsonl")]


MODEL = "claude-sonnet-5-5"
PRICE = {"claude-sonnet-5-5": (2e-6, 10e-6), "claude-haiku-4-5": (1e-6, 5e-6)}


def params(chunk):
    body = "\n\n".join(f"[{j + 1}] {' '.join(d['text'].split())[:700]}" for j, d in enumerate(chunk))
    cfg = {"format": {"type": "json_schema", "schema": SCHEMA}}
    if MODEL.startswith("claude-sonnet"):
        cfg["effort"] = "low"
    return dict(model=MODEL, max_tokens=16000, output_config=cfg,
                messages=[{"role": "user", "content": PROMPT.format(tweets=body)}])


def parse(m, chunk):
    g = {x["id"]: x["gloss"] for x in json.loads(next(b.text for b in m.content if b.type == "text"))["items"]}
    return {d["_id"]: g[j + 1] for j, d in enumerate(chunk) if j + 1 in g}


def chunks(docs):
    return [docs[i: i + PER_CALL] for i in range(0, len(docs), PER_CALL)]


def pilot(args):
    from concurrent.futures import ThreadPoolExecutor
    client = anthropic.Anthropic(max_retries=8)
    docs = random.Random(2).sample(corpus(), args.n)
    t = time.time()
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda c: (c, client.messages.create(**params(c))), chunks(docs)))
    tin = sum(m.usage.input_tokens for _, m in res)
    tout = sum(m.usage.output_tokens for _, m in res)
    G = {}
    for c, m in res:
        G.update(parse(m, c))
    for d in docs[:8]:
        print("TWEET:", " ".join(d["text"].split())[:150], "\nGLOSS:", G.get(d["_id"]), "\n")
    pi, po = PRICE[MODEL]
    per = (tin * pi + tout * po) / len(docs)
    print(f"{len(G)}/{len(docs)} glossed, {time.time() - t:.0f}s; {tin:,} in / {tout:,} out; "
          f"${per * 1000:.3f} per 1k tweets -> full corpus ~${per * 72122 / 2:.2f} at batch price")


def submit(args):
    client = anthropic.Anthropic()
    cs = chunks(corpus())
    reqs = [{"custom_id": f"c{i:05d}", "params": params(c)} for i, c in enumerate(cs)]
    b = client.messages.batches.create(requests=reqs)
    json.dump({"batch_id": b.id, "model": MODEL}, open(OUT / "gloss_batch.json", "w"))
    print(f"submitted {len(reqs)} requests ({sum(map(len, cs))} tweets) as {b.id}")


def collect(args):
    client = anthropic.Anthropic()
    bid = json.load(open(OUT / "gloss_batch.json"))["batch_id"]
    b = client.messages.batches.retrieve(bid)
    if b.processing_status != "ended":
        print(b.processing_status, b.request_counts)
        return
    cs, G, bad, tin, tout = chunks(corpus()), {}, [], 0, 0
    for r in client.messages.batches.results(bid):
        i = int(r.custom_id[1:])
        if r.result.type != "succeeded" or r.result.message.stop_reason != "end_turn":
            bad.append(i)
            continue
        m = r.result.message
        tin, tout = tin + m.usage.input_tokens, tout + m.usage.output_tokens
        G.update(parse(m, cs[i]))
    with open(OUT / "glosses.jsonl", "w") as f:
        for d, g in G.items():
            f.write(json.dumps({"_id": d, "gloss": g}) + "\n")
    pi, po = PRICE[MODEL]
    print(f"{len(G)} glosses; {len(bad)} failed requests; ~${(tin * pi + tout * po) / 2:.2f}")


def embed(args):
    """Embed every gloss once (shared corpus), then score the current task's queries against them,
    with and without the query instruction (descriptions vs descriptions is nearly symmetric)."""
    import os

    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    task = os.environ.get("OBLIQ_TASK", "twitter")
    model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cuda",
                                model_kwargs={"torch_dtype": torch.float16})
    path = ROOT / "runs" / "twitter" / "gloss_doc_emb.npy"
    if not path.exists():
        G = {r["_id"]: r["gloss"] for r in map(json.loads, open(OUT / "glosses.jsonl"))}
        texts = [G.get(d["_id"], d["text"]) for d in corpus()]  # the one unglossed tweet keeps its text
        np.save(path, model.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False))
    D = np.load(path)
    qs = [json.loads(l)["text"] for l in open(ROOT / "data" / task / "queries.jsonl")]
    out = ROOT / "runs" / task
    out.mkdir(exist_ok=True)
    for name, kw in [("gloss", {"prompt_name": "query"}), ("gloss_sym", {})]:
        Q = model.encode(qs, normalize_embeddings=True, **kw)
        np.save(out / f"{name}_scores.npy", (Q @ D.T).astype(np.float32))
    print("saved gloss scores for", task)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pilot", "submit", "collect", "embed"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--model", default=MODEL, choices=list(PRICE))
    a = ap.parse_args()
    MODEL = a.model
    {"pilot": pilot, "submit": submit, "collect": collect, "embed": embed}[a.cmd](a)
