"""Congress: tip-of-the-tongue retrieval of one hearing passage from a hazy, partly wrong recollection.

First stages: base = dense + BM25 on the post; hyde = base + dense/BM25 on a Sonnet-imagined transcript
excerpt for the post (query-time API). Verifier: Sonnet listwise rerank of the top K, either aligned
(the post misremembers 1-2 details on purpose; match the exchange, not the facts) or generic.

    OBLIQ_TASK=congress_synth python congress_big.py hyde            # Sonnet, then embed + BM25 (GPU)
    OBLIQ_TASK=congress_synth python congress_big.py rerank-submit --first hyde --variant aligned
    OBLIQ_TASK=congress_synth python congress_big.py rerank-collect --first hyde --variant aligned
    OBLIQ_TASK=congress_synth python congress_big.py eval
Real queries (OBLIQ_TASK=congress) are refused without --final.
"""
import argparse
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from common import TASK, evaluate, load, rank
from score import rrf

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / TASK
OUT = ROOT / "congress_big" / TASK
PRICE = {"claude-sonnet-5-5": (2e-6, 10e-6), "claude-haiku-4-5": (1e-6, 5e-6), "claude-opus-5-5": (4e-6, 20e-6)}

HYDE = """Someone is trying to find a moment from a US congressional hearing. Their description is below. It is a hazy memory: no names, dates or committees, and it may get one or two details wrong.

Write the transcript excerpt they are probably remembering, the way it would appear in an official hearing transcript: speaker labels such as "Mr. ___." or "Senator ___." or "Ms. ___.", the questions and answers in formal transcript language, and the policy terms, programs, documents and numbers such an exchange would likely contain. About 250 words. Output only the excerpt.

DESCRIPTION
{query}"""

ALIGNED = """You are helping someone find a moment from a US congressional hearing that they half-remember. Their post is below, followed by {k} candidate transcript passages.

The post is a hazy recollection: it leaves out names, dates and committees, describes the exchange in experiential terms (the dynamic, the tone, the rhetorical moves), and deliberately gets one or two details WRONG (for example the chamber, the era, a role, a number, or which side said what). Do not rule a passage out because it contradicts a detail or two. Rank the passages by how likely each is the exchange the person is remembering, judging the overall exchange: who is pressing whom, the dynamic between them, the emotional register, the rhetorical moves and any distinctive specifics.

POST
{query}

CANDIDATES
{cands}

Return the candidate numbers in order, most likely first, each exactly once."""

GENERIC = """Below are a QUERY and {k} CANDIDATE passages. Rank the candidates by relevance to the query.

QUERY
{query}

CANDIDATES
{cands}

Return the candidate numbers in order, most relevant first, each exactly once."""

RANK_SCHEMA = {"type": "object", "properties": {"ranking": {"type": "array", "items": {"type": "integer"}}},
               "required": ["ranking"], "additionalProperties": False}


def hyde_qwen(args):
    """Same rewrite prompt on Qwen3-8B (a model family that took no part in writing the synthetic queries)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    corpus, queries, _ = load()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", padding_side="left")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype=torch.float16).cuda().eval()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "hyde_qwen.jsonl", "w") as f:
        for i in range(0, len(queries), 16):
            qs = queries[i: i + 16]
            prompts = [tok.apply_chat_template([{"role": "user", "content": HYDE.format(query=q["text"])}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False) for q in qs]
            x = tok(prompts, return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                y = model.generate(**x, max_new_tokens=450, do_sample=False)
            for q, ids in zip(qs, y[:, x.input_ids.shape[1]:]):
                f.write(json.dumps({"qid": q["_id"], "text": tok.decode(ids, skip_special_tokens=True).strip()}) + "\n")
    print("qwen rewrites written")


def hyde(args):
    import anthropic
    import bm25s
    import Stemmer
    import torch
    from sentence_transformers import SentenceTransformer
    corpus, queries, _ = load()
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / ("hyde.jsonl" if args.source == "sonnet" else "hyde_qwen.jsonl")
    done = {r["qid"]: r["text"] for r in map(json.loads, open(p))} if p.exists() else {}
    client, lock, tot = anthropic.Anthropic(max_retries=8), threading.Lock(), [0, 0]

    def one(q):
        m = client.messages.create(model="claude-sonnet-5-5", max_tokens=4000, output_config={"effort": "low"},
                                   messages=[{"role": "user", "content": HYDE.format(query=q["text"])}])
        t = next((b.text for b in m.content if b.type == "text"), "").strip()
        with lock:
            tot[0] += m.usage.input_tokens
            tot[1] += m.usage.output_tokens
            with open(p, "a") as f:
                f.write(json.dumps({"qid": q["_id"], "text": t, "usage": [m.usage.input_tokens, m.usage.output_tokens]}) + "\n")

    todo = [q for q in queries if q["_id"] not in done] if args.source == "sonnet" else []
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, todo))
    print(f"{len(todo)} rewrites; ~${tot[0] * 2e-6 + tot[1] * 10e-6:.2f}", flush=True)
    tag = "" if args.source == "sonnet" else "_qwen"
    H = {r["qid"]: r["text"] for r in map(json.loads, open(p))}
    ht = [H.get(q["_id"]) or q["text"] for q in queries]
    m = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cuda", model_kwargs={"torch_dtype": torch.float16})
    D = np.load(ROOT / "runs" / "congress" / "qwen3_doc_emb.npy").astype(np.float32)
    E = m.encode(ht, normalize_embeddings=True)  # transcript-like text: encoded like a document
    np.save(RUNS / f"hyde{tag}_dense_scores.npy", (E @ D.T).astype(np.float32))
    stem = Stemmer.Stemmer("english")
    bm = bm25s.BM25()
    bm.index(bm25s.tokenize([d["text"] for d in corpus], stopwords="en", stemmer=stem, show_progress=False),
             show_progress=False)
    qt = bm25s.tokenize(ht, stopwords="en", stemmer=stem, show_progress=False, return_ids=False)
    np.save(RUNS / f"hyde{tag}_bm25_scores.npy", np.stack([bm.get_scores(t) for t in qt]).astype(np.float32))
    print("saved hyde scores")


PARTS = {"text": ["qwen3-0.6b", "bm25"], "hyde": ["hyde_dense", "hyde_bm25"], "hydeqwen": ["hyde_qwen_dense", "hyde_qwen_bm25"],
         "desc": ["desc"], "descsym": ["desc_sym"]}
FIRSTS = ("base", "hyde", "hydeqwen", "desc", "descsym", "text+desc", "hyde+desc", "base+hyde+desc")


def first_scores(name):
    """name: '+'-joined components of PARTS (RRF over all their score lists); 'base' = text, and the
    historical names 'hyde'/'hydeqwen' include the text lists too."""
    comps = {"base": ["text"], "hyde": ["text", "hyde"], "hydeqwen": ["text", "hydeqwen"]}.get(name, name.split("+"))
    comps = ["text" if c == "base" else c for c in comps]
    return rrf(*(np.load(RUNS / f"{p}_scores.npy") for c in comps for p in PARTS[c]))


def first_stage(name, depth=1000):
    if name == "cascade":  # local cascade (cascade.py): rewrite first stage -> Reranker-0.6B -> Qwen3-8B
        import cascade
        st = cascade.orderings(max(cascade.STAGES))
        if len(st) <= max(cascade.STAGES) or len(st[-1]) < len(st[0]):
            raise FileNotFoundError("cascade stages incomplete")
        return {q: r[:depth] for q, r in st[-1].items()}
    corpus, queries, ex = load()
    ids = [d["_id"] for d in corpus]
    S = first_scores(name)
    return {q["_id"]: rank(S[i], ids, ex.get(q["_id"], []), k=depth) for i, q in enumerate(queries)}


def state(args):
    return OUT / f"rerank_{args.first}_{args.variant}_k{args.k}_{args.model.split('-')[1]}"


def rerank_submit(args):
    import anthropic
    corpus, queries, _ = load()
    text = {d["_id"]: " ".join(d["text"].split())[:2500] for d in corpus}
    base = first_stage(args.first, args.k)
    template = ALIGNED if args.variant == "aligned" else GENERIC
    cfg = {"format": {"type": "json_schema", "schema": RANK_SCHEMA}, "effort": args.effort}
    reqs, cands = [], {}
    for q in queries:
        c = random.Random(q["_id"]).sample(base[q["_id"]][: args.k], args.k)
        cands[q["_id"]] = c
        body = "\n\n".join(f"[{j + 1}] {text[d]}" for j, d in enumerate(c))
        reqs.append({"custom_id": q["_id"], "params": dict(
            model=args.model, max_tokens=32000, output_config=cfg,
            messages=[{"role": "user", "content": template.format(k=args.k, query=q["text"], cands=body)}])})
    OUT.mkdir(parents=True, exist_ok=True)
    b = anthropic.Anthropic().messages.batches.create(requests=reqs)
    json.dump({"batch_id": b.id, "cands": cands}, open(str(state(args)) + "_batch.json", "w"))
    print(f"submitted {len(reqs)} as {b.id}")


def rerank_collect(args):
    import anthropic
    client = anthropic.Anthropic()
    st = json.load(open(str(state(args)) + "_batch.json"))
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
        rows.append({"qid": r.custom_id, "order": list(dict.fromkeys(c[j - 1] for j in order if 1 <= j <= len(c))),
                     "usage": [m.usage.input_tokens, m.usage.output_tokens]})
    with open(str(state(args)) + ".jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    pi, po = PRICE[args.model]
    cost = np.mean([u[0] * pi + u[1] * po for u in (r["usage"] for r in rows)])
    print(f"collected {len(rows)}; failed {len(bad)}; ${cost:.4f}/query online (${cost * len(rows) / 2:.2f} paid at batch price)")


def apply(base, rows):
    O = {r["qid"]: r["order"] for r in rows}
    out = {}
    for q, r in base.items():
        top = O.get(q, [])
        out[q] = top + [d for d in r if d not in set(top)]
    return out


def eval_(args):
    corpus, queries, ex = load()
    ids = [d["_id"] for d in corpus]
    print(f"{'system':48s} | nDCG@10  R@10  R@100  R@1000 | $/query   ({TASK}, n={len(queries)})")

    def show(name, run, cost=""):
        e = evaluate(run)
        from common import load_qrels
        qr = load_qrels()
        r10, r1000 = (np.mean([any(d in qr[q] for d in run[q][:k]) for q in qr]) for k in (10, 1000))
        print(f"{name:48s} | {e['ndcg@10']:7.3f} {r10:5.3f} {e['recall@100']:6.3f} {r1000:6.3f} | {cost}", flush=True)

    for name in ("bm25", "qwen3-0.6b"):
        S = np.load(RUNS / f"{name}_scores.npy")
        show(name, {q["_id"]: rank(S[i], ids, ex.get(q["_id"], []), k=1000) for i, q in enumerate(queries)})
    for first in (args.firsts or FIRSTS):
        try:
            base = first_stage(first)
        except FileNotFoundError:
            continue
        show(f"first stage: {first}", base)
        for f in sorted(OUT.glob(f"rerank_{first}_*.jsonl")):
            rows = list(map(json.loads, open(f)))
            _, _, variant, k, model = f.stem.split("_")
            pi, po = next(v for n, v in PRICE.items() if model in n)
            cost = np.mean([u[0] * pi + u[1] * po for u in (r["usage"] for r in rows)])
            show(f"  + {model} {variant} rerank top {k[1:]}", apply(base, rows), f"{cost:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["hyde", "hyde-qwen", "rerank-submit", "rerank-collect", "eval"])
    ap.add_argument("--source", default="sonnet", choices=["sonnet", "qwen"])
    ap.add_argument("--first", default="hyde")
    ap.add_argument("--firsts", nargs="*", help="eval: first stages to show (default: all)")
    ap.add_argument("--variant", default="aligned", choices=["aligned", "generic"])
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--model", default="claude-sonnet-5-5", choices=list(PRICE))
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    if TASK == "congress" and not a.final:
        raise SystemExit("congress holds the real queries, which are test-only; pass --final for the frozen run")
    {"hyde": hyde, "hyde-qwen": hyde_qwen, "rerank-submit": rerank_submit, "rerank-collect": rerank_collect, "eval": eval_}[a.cmd](a)
