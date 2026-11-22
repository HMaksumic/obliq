"""EnrichIndex-style generic enrichment (Chen et al., COLM 2025) as a baseline for Math: the paper's
own BRIGHT prompts (App. B.2, Table 11) for a purpose paragraph, a summary paragraph and up to 20 QA
pairs per problem; scored as a weighted sum of query similarity to the problem and to each enrichment
(their Eq. 1). Same model as our own Math enrichment (Sonnet) so the generic baseline is not weaker.

    python enrich_generic.py pilot --n 10
    python enrich_generic.py submit / collect             # Message Batches over the 3,508 problems
    OBLIQ_TASK=math_synth python enrich_generic.py embed  # GPU; writes runs/<task>/enrich_*_scores.npy
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC, OUT = ROOT / "data" / "math", ROOT / "enrich_generic"
MODEL = "claude-sonnet-5-5"
FIELDS = ("purpose", "summary", "qa")

# Verbatim from EnrichIndex App. B.2, Table 11 (the three prompts, asked together in one call).
PROMPT = """// Purpose
Given the following technical text, describe the purpose of this text in layman's terms in one paragraph. If you do not think the text is semantically meaningful, output None.
// Summary
Given the following technical text, summarize this text in layman's terms in one paragraph. If you do not think the text is semantically meaningful, output None.
// QA pairs
Given the following technical text, generate at most 20 distinct question-answer pairs on this text. The questions should be general, and phrased in layman's terms, using vocabulary that can be distinct from the text, but still requires explicit or implicit knowledge from the text.

Answer all three in the JSON fields purpose, summary and qa_pairs.

{document}"""

SCHEMA = {"type": "object", "properties": {
    "purpose": {"type": "string"}, "summary": {"type": "string"},
    "qa_pairs": {"type": "array", "items": {"type": "object", "properties": {
        "question": {"type": "string"}, "answer": {"type": "string"}},
        "required": ["question", "answer"], "additionalProperties": False}}},
    "required": ["purpose", "summary", "qa_pairs"], "additionalProperties": False}


def corpus():
    return [json.loads(l) for l in open(SRC / "corpus.jsonl")]


def params(d):
    return dict(model=MODEL, max_tokens=8000,
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
                messages=[{"role": "user", "content": PROMPT.format(document=d["text"].strip()[:6000])}])


def parse(m):
    r = json.loads(next(b.text for b in m.content if b.type == "text"))
    return {"purpose": r["purpose"], "summary": r["summary"],
            "qa": " ".join(f"Q: {x['question']} A: {x['answer']}" for x in r["qa_pairs"])}


def pilot(args):
    from concurrent.futures import ThreadPoolExecutor

    import anthropic
    client = anthropic.Anthropic(max_retries=8)
    docs = corpus()[: args.n]
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda d: client.messages.create(**params(d)), docs))
    tin, tout = sum(m.usage.input_tokens for m in res), sum(m.usage.output_tokens for m in res)
    print(json.dumps(parse(res[0]), indent=1)[:1500])
    per = (tin * 2e-6 + tout * 10e-6) / len(docs)
    print(f"{tin:,} in / {tout:,} out for {len(docs)} docs; full corpus ~${per * 3508 / 2:.2f} at batch price")


def submit(args):
    import anthropic
    OUT.mkdir(exist_ok=True)
    reqs = [{"custom_id": f"d{i:05d}", "params": params(d)} for i, d in enumerate(corpus())]
    b = anthropic.Anthropic().messages.batches.create(requests=reqs)
    json.dump({"batch_id": b.id}, open(OUT / "batch.json", "w"))
    print(f"submitted {len(reqs)} as {b.id}")


def collect(args):
    import anthropic
    client = anthropic.Anthropic()
    bid = json.load(open(OUT / "batch.json"))["batch_id"]
    b = client.messages.batches.retrieve(bid)
    if b.processing_status != "ended":
        print(b.processing_status, b.request_counts)
        return
    C, n, bad, tin, tout = corpus(), 0, 0, 0, 0
    with open(OUT / "enrich.jsonl", "w") as f:
        for r in client.messages.batches.results(bid):
            if r.result.type != "succeeded" or r.result.message.stop_reason != "end_turn":
                bad += 1
                continue
            m = r.result.message
            tin, tout = tin + m.usage.input_tokens, tout + m.usage.output_tokens
            f.write(json.dumps({"_id": C[int(r.custom_id[1:])]["_id"], **parse(m)}) + "\n")
            n += 1
    print(f"collected {n}; {bad} failed; ~${(tin * 2e-6 + tout * 10e-6) / 2:.2f}")


def embed(args):
    """Document-side embeddings once (shared by math and math_synth), query scores per task."""
    import os

    import torch
    from sentence_transformers import SentenceTransformer
    task = os.environ.get("OBLIQ_TASK", "math")
    model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cuda", model_kwargs={"torch_dtype": torch.float16})
    C = corpus()
    E = {r["_id"]: r for r in map(json.loads, open(OUT / "enrich.jsonl"))}
    for fld in FIELDS:
        p = OUT / f"doc_emb_{fld}.npy"
        if not p.exists():
            texts = [E[d["_id"]][fld] if d["_id"] in E else d["text"] for d in C]  # unenriched: fall back to text
            np.save(p, model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False))
    qs = [json.loads(l)["text"] for l in open(ROOT / "data" / task / "queries.jsonl")]
    Q = model.encode(qs, prompt_name="query", batch_size=32, normalize_embeddings=True)
    runs = ROOT / "runs" / ("" if task == "math" else task)
    for fld in FIELDS:
        np.save(runs / f"enrich_{fld}_scores.npy", (Q @ np.load(OUT / f"doc_emb_{fld}.npy").T).astype(np.float32))
    print("saved enrichment scores for", task)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pilot", "submit", "collect", "embed"])
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    {"pilot": pilot, "submit": submit, "collect": collect, "embed": embed}[a.cmd](a)
