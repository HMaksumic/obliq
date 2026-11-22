"""Frozen run 1: LUAR-MUD first stage, then one listwise Sonnet call that ranks the top K (Message Batches API).

Also holds the ablations that tested results/PREDICTION_writing.md on the synthetic set: LLM style
descriptions as an extra index-time signal, and the aligned (judge authorship by style, ignore topic) vs
generic (plain relevance) rerank prompt. Needs runs/<task>/luar_scores.npy (embed.py luar); eval also shows
baselines.py and embed.py style if they were run. Outputs go to writing_big/<task>/ (gitignored).

    OBLIQ_TASK=writing_synth2 python writing_big.py describe-submit / describe-collect
    OBLIQ_TASK=writing_synth2 python writing_big.py embed-desc              # GPU
    OBLIQ_TASK=writing_synth2 python writing_big.py rerank-submit --variant aligned
    OBLIQ_TASK=writing_synth2 python writing_big.py rerank-collect --variant aligned
    OBLIQ_TASK=writing_synth2 python writing_big.py eval
Real queries (OBLIQ_TASK=writing) are refused without --final.
"""
import argparse
import json
import random
import numpy as np

from common import REAL, ROOT, TASK, evaluate, load, runs_dir
from score import rrf, run_of
from verifier import PRICE

RUNS = runs_dir()
OUT = ROOT / "writing_big" / TASK

STYLE_PROMPT = """Describe the writing style of the passage below so that another passage by the same author, on a completely different topic, could be recognized from your description. Cover voice and persona, sentence length and rhythm, punctuation and formatting habits, vocabulary and register, and any recurring tics. Do not mention the topic or the content. 60 to 100 words.

PASSAGE
{text}"""

# Aligned with the task's relevance criterion (same author; style, not topic).
ALIGNED = """You are an expert in authorship analysis and stylometry. Below are a QUERY passage and {k} CANDIDATE passages. Rank the candidates by how likely each was written by the same author as the query.

Judge writing style, not topic: sentence rhythm and syntactic patterns, hedging and epistemic stance, characteristic vocabulary and phrasing, punctuation and formatting habits, tone and rhetorical posture. The same author writes about many different topics, so a candidate on the same topic as the query is NOT more likely to be by the same author for that reason.

QUERY
{query}

CANDIDATES
{cands}

Return the candidate numbers in order, most likely same author first, each exactly once."""

# Generic relevance reranker, as used off the shelf.
GENERIC = """Below are a QUERY passage and {k} CANDIDATE passages. Rank the candidates by relevance to the query.

QUERY
{query}

CANDIDATES
{cands}

Return the candidate numbers in order, most relevant first, each exactly once."""

RANK_SCHEMA = {"type": "object", "properties": {"ranking": {"type": "array", "items": {"type": "integer"}}},
               "required": ["ranking"], "additionalProperties": False}


def corpus_and_queries():
    corpus, queries, ex = load()
    return corpus, queries, ex, [d["_id"] for d in corpus]


def describe_submit(args):
    import anthropic
    corpus, queries, *_ = corpus_and_queries()
    items = [("d" + d["_id"], d["text"]) for d in corpus] + [("q" + q["_id"], q["text"]) for q in queries]
    reqs = [{"custom_id": cid, "params": dict(model="claude-haiku-4-5", max_tokens=600, messages=[
        {"role": "user", "content": STYLE_PROMPT.format(text=t[:4000])}])} for cid, t in items]
    OUT.mkdir(parents=True, exist_ok=True)
    b = anthropic.Anthropic().messages.batches.create(requests=reqs)
    json.dump({"batch_id": b.id}, open(OUT / "describe_batch.json", "w"))
    print(f"submitted {len(reqs)} as {b.id}")


def describe_collect(args):
    import anthropic
    client = anthropic.Anthropic()
    bid = json.load(open(OUT / "describe_batch.json"))["batch_id"]
    b = client.messages.batches.retrieve(bid)
    if b.processing_status != "ended":
        print(b.processing_status, b.request_counts)
        return
    n, tin, tout = 0, 0, 0
    with open(OUT / "styles.jsonl", "w") as f:
        for r in client.messages.batches.results(bid):
            if r.result.type != "succeeded":
                continue
            m = r.result.message
            tin, tout = tin + m.usage.input_tokens, tout + m.usage.output_tokens
            t = next((x.text for x in m.content if x.type == "text"), "").strip()
            f.write(json.dumps({"id": r.custom_id, "style": t}) + "\n")
            n += 1
    print(f"collected {n}; batch cost ~${(tin * 1e-6 + tout * 5e-6) / 2:.2f}")


def embed_desc(args):
    import torch
    from sentence_transformers import SentenceTransformer
    corpus, queries, *_ = corpus_and_queries()
    S = {r["id"]: r["style"] for r in map(json.loads, open(OUT / "styles.jsonl"))}
    model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cuda", model_kwargs={"torch_dtype": torch.float16})
    D = model.encode([S.get("d" + d["_id"], "") for d in corpus], batch_size=64, normalize_embeddings=True)
    Q = model.encode([S.get("q" + q["_id"], "") for q in queries], batch_size=64, normalize_embeddings=True)
    np.save(RUNS / "styledesc_scores.npy", (Q @ D.T).astype(np.float32))
    print("saved styledesc scores")


def first_stage():
    corpus, queries, ex, ids = corpus_and_queries()
    return run_of(np.load(RUNS / "luar_scores.npy"), queries, ids, ex)


def rerank_state(args):
    return OUT / f"rerank_{args.variant}_k{args.k}_{args.model.split('-')[1]}"


def rerank_submit(args):
    import anthropic
    corpus, queries, *_ = corpus_and_queries()
    text = {d["_id"]: " ".join(d["text"].split())[:3000] for d in corpus}
    base = first_stage()
    template = ALIGNED if args.variant == "aligned" else GENERIC
    cfg = {"format": {"type": "json_schema", "schema": RANK_SCHEMA}}
    if "haiku" not in args.model:
        cfg["effort"] = args.effort
    reqs, cands = [], {}
    for q in queries:
        c = random.Random(q["_id"]).sample(base[q["_id"]][: args.k], args.k)
        cands[q["_id"]] = c
        body = "\n\n".join(f"[{j + 1}] {text[d]}" for j, d in enumerate(c))
        prompt = template.format(k=args.k, query=" ".join(q["text"].split())[:3000], cands=body)
        reqs.append({"custom_id": q["_id"], "params": dict(model=args.model, max_tokens=32000, output_config=cfg,
                                                          messages=[{"role": "user", "content": prompt}])})
    OUT.mkdir(parents=True, exist_ok=True)
    b = anthropic.Anthropic().messages.batches.create(requests=reqs)
    json.dump({"batch_id": b.id, "cands": cands}, open(str(rerank_state(args)) + "_batch.json", "w"))
    print(f"submitted {len(reqs)} as {b.id}")


def rerank_collect(args):
    import anthropic
    client = anthropic.Anthropic()
    st = json.load(open(str(rerank_state(args)) + "_batch.json"))
    b = client.messages.batches.retrieve(st["batch_id"])
    if b.processing_status != "ended":
        print(b.processing_status, b.request_counts)
        return
    rows, bad = [], []
    for r in client.messages.batches.results(st["batch_id"]):
        m = r.result.message if r.result.type == "succeeded" else None
        if m is None or m.stop_reason != "end_turn":
            bad.append(r.custom_id)
            continue
        c = st["cands"][r.custom_id]
        order = json.loads(next(x.text for x in m.content if x.type == "text"))["ranking"]
        ranked = list(dict.fromkeys(c[j - 1] for j in order if 1 <= j <= len(c)))
        rows.append({"qid": r.custom_id, "order": ranked, "usage": [m.usage.input_tokens, m.usage.output_tokens]})
    with open(str(rerank_state(args)) + ".jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    pi, po = PRICE[args.model]
    cost = np.mean([u[0] * pi + u[1] * po for u in (r["usage"] for r in rows)])
    print(f"collected {len(rows)}; failed {bad}; ${cost:.4f}/query online (${cost * len(rows) / 2:.2f} paid at batch price)")


def apply(base, rows):
    O = {r["qid"]: r["order"] for r in rows}
    out = {}
    for q, r in base.items():
        if q not in O:
            out[q] = r
            continue
        top = O[q] + [d for d in r[:len(O[q])] if d not in set(O[q])]
        out[q] = top + [d for d in r if d not in set(top)]
    return out


def eval_(args):
    corpus, queries, ex, ids = corpus_and_queries()
    R = lambda S: run_of(S, queries, ids, ex)
    L = np.load(RUNS / "luar_scores.npy")
    print(f"{'system':52s} | nDCG@10  R@100 | $/query   ({TASK}, n={len(queries)})")

    def show(name, run, cost=""):
        e = evaluate(run)
        print(f"{name:52s} | {e['ndcg@10']:7.3f} {e['recall@100']:6.3f} | {cost}", flush=True)

    for name in ("bm25", "qwen3-0.6b", "style"):
        if (RUNS / f"{name}_scores.npy").exists():
            show(name, R(np.load(RUNS / f"{name}_scores.npy")))
    base = R(L)
    show("LUAR-MUD (first stage)", base)
    if (RUNS / "styledesc_scores.npy").exists():
        Sd = np.load(RUNS / "styledesc_scores.npy")
        show("LLM style descriptions alone", R(Sd))
        show("LUAR + LLM style descriptions (RRF)", R(rrf(L, Sd)))
        for w in (0.25, 0.5):
            z = lambda X: (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)
            show(f"LUAR + {w} x LLM style descriptions (z-score sum)", R(z(L) + w * z(Sd)))
    for f in sorted(OUT.glob("rerank_*.jsonl")):
        rows = list(map(json.loads, open(f)))
        _, variant, k, model = f.stem.split("_")
        pi, po = next(v for n, v in PRICE.items() if model in n)
        cost = np.mean([u[0] * pi + u[1] * po for u in (r["usage"] for r in rows)])
        tag = "" if len(rows) == len(base) else f" [{len(rows)}/{len(base)} q]"
        show(f"LUAR + {model} {variant} rerank top {k[1:]}{tag}", apply(base, rows), f"{cost:.4f}")


COMMANDS = {"describe-submit": describe_submit, "describe-collect": describe_collect, "embed-desc": embed_desc,
            "rerank-submit": rerank_submit, "rerank-collect": rerank_collect, "eval": eval_}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=list(COMMANDS))
    ap.add_argument("--variant", default="aligned", choices=["aligned", "generic"])
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--model", default="claude-sonnet-5-5", choices=list(PRICE))
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    if TASK == REAL and not a.final:
        raise SystemExit(f"{REAL} holds the real queries, which are test-only; pass --final for the frozen run")
    COMMANDS[a.cmd](a)
