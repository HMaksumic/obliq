"""Big-model listwise 0-3 grader over a Twitter first stage (same recipe as Math's rerank.py).

First stages: "gloss" = index-time stance descriptions + tweets (no query-time API);
"hyde" = the same plus Sonnet example tweets for the query (query-time API).

    OBLIQ_TASK=twitter_synth2 python tw_rerank.py run --first hyde --k 100 --model claude-sonnet-5-5
    OBLIQ_TASK=twitter_synth2 python tw_rerank.py eval
Real queries (OBLIQ_TASK=twitter) are refused without --final: they are test-only.
"""
import argparse
import json
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OBLIQ_TASK", "twitter")
import numpy as np

from common import TASK, evaluate, load, load_qrels, rank
from rerank import SCHEMA
from score import rrf, run_of

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "rerank"
PRICE = {"claude-sonnet-5-5": (2e-6, 10e-6), "claude-haiku-4-5": (1e-6, 5e-6), "claude-opus-5-5": (4e-6, 20e-6)}
RUNS = ROOT / "runs" / TASK

PROMPT = """You are judging a retrieval task over tweets about the 2025-26 military conflict involving Iran, Israel and the United States. The search request describes a stance that the wanted tweets take, often implicitly: through sarcasm, irony, insinuation, hedging or selective framing rather than an explicit statement. The request deliberately paraphrases names and places (for example "the Levantine ally" for Israel, "the American head of state" for the US president).

Grade every candidate tweet:
3 = clearly takes the described stance, explicitly or implicitly
2 = mostly takes it, or takes a closely related part of it
1 = touches the same subject or a neighboring stance, but does not take this one
0 = unrelated, or takes a different or opposing stance

SEARCH REQUEST
{query}

CANDIDATES
{cands}

Return a grade for each of the {k} candidates, by number."""

# The benchmark's gold comes only from tweets labeled implicit, and its own example negative states the
# stance outright (paper App. D.1, Table 5), so this variant ranks outright statements below implicit ones.
PROMPT_IMPLICIT = """You are judging a retrieval task over tweets about the 2025-26 military conflict involving Iran, Israel and the United States. The search request asks for tweets that express a stance IMPLICITLY: through sarcasm, irony, insinuation, hedging, euphemism, selective framing or a rhetorical question, so that the point has to be read between the lines. Tweets that state the position outright, and news reports or factual statements about the topic, are NOT what the request wants, even when they agree with the stance. The request deliberately paraphrases names and places (for example "the Levantine ally" for Israel, "the American head of state" for the US president).

Grade every candidate tweet:
3 = takes the described stance, and does so implicitly
2 = implicitly takes most of the stance, or a closely related part of it
1 = states the described stance outright, or implicitly takes only a neighboring stance
0 = unrelated, or takes a different or opposing stance

SEARCH REQUEST
{query}

CANDIDATES
{cands}

Return a grade for each of the {k} candidates, by number."""


def first_stage(name):
    corpus, queries, ex = load()
    ids = [d["_id"] for d in corpus]
    parts = [np.load(RUNS / "gloss_scores.npy"), np.load(RUNS / "qwen3-0.6b_scores.npy")]
    if name in ("hyde", "screen"):
        parts.append(np.load(RUNS / "hyde_sonnet_scores.npy"))
    S = rrf(*parts)
    if name != "screen":
        return run_of(S, queries, ids, ex)
    # Qwen3-8B p(yes) over the top 1000 (qwen_rerank.py, QRR_K=1000 QRR_FIRST=hyde), fused with the first-stage rank.
    P = {}
    for f in OUT.glob(f"qwen_{TASK}_plain_k1000_hyde_s*of*.json"):
        P.update(json.load(open(f)))
    out = {}
    for i, q in enumerate(queries):
        r = rank(S[i], ids, ex.get(q["_id"], []), k=1000)
        pr = {d: j for j, d in enumerate(sorted(r, key=lambda d: -P[q["_id"]][d]))}
        out[q["_id"]] = sorted(r, key=lambda d: -(1 / (60 + pr[d]) + 1 / (60 + r.index(d))))
    return out


def path(first, k, model, prompt="std"):
    tag = "" if prompt == "std" else f"_{prompt}"
    return OUT / f"tw_grades_{TASK}_{first}_k{k}_{model.split('-')[1]}{tag}.jsonl"


def grades(first, k, model, prompt="std"):
    p = path(first, k, model, prompt)
    return {r["qid"]: r["grades"] for r in map(json.loads, open(p))} if p.exists() else {}


def run(args):
    import anthropic
    corpus, queries, _ = load()
    texts = {d["_id"]: d["text"] for d in corpus}
    qtext = {q["_id"]: q["text"] for q in queries}
    base = first_stage(args.first)
    done = grades(args.first, args.k, args.model, args.prompt)
    template = PROMPT_IMPLICIT if args.prompt == "implicit" else PROMPT
    todo = [q for q in qtext if q not in done][: args.limit]
    client = anthropic.Anthropic(max_retries=8)
    lock, tot = threading.Lock(), [0, 0]
    OUT.mkdir(exist_ok=True)
    cfg = {"format": {"type": "json_schema", "schema": SCHEMA}}
    if "haiku" not in args.model:
        cfg["effort"] = args.effort

    def one(qid):
        cands = random.Random(qid).sample(base[qid][: args.k], args.k)
        body = "\n\n".join(f"[{j + 1}] {' '.join(texts[d].split())[:1000]}" for j, d in enumerate(cands))
        with client.messages.stream(
                model=args.model, max_tokens=32000, output_config=cfg,
                messages=[{"role": "user", "content": template.format(query=qtext[qid], cands=body, k=args.k)}]) as st:
            m = st.get_final_message()
        if m.stop_reason != "end_turn":
            print(qid, "failed:", m.stop_reason, flush=True)
            return
        g = {x["id"]: x["grade"] for x in json.loads(next(b.text for b in m.content if b.type == "text"))["grades"]}
        with lock:
            tot[0] += m.usage.input_tokens
            tot[1] += m.usage.output_tokens
            with open(path(args.first, args.k, args.model, args.prompt), "a") as f:
                f.write(json.dumps({"qid": qid, "grades": {d: g.get(j + 1, 0) for j, d in enumerate(cands)},
                                    "usage": [m.usage.input_tokens, m.usage.output_tokens]}) + "\n")

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(one, todo))
    pi, po = PRICE[args.model]
    cost = tot[0] * pi + tot[1] * po
    print(f"{len(todo)} queries; {tot[0]:,} in / {tot[1]:,} out (~${cost:.2f}, ${cost / max(1, len(todo)):.4f}/query)")


PASS2 = """You are ranking the final results of a search over tweets about the 2025-26 military conflict involving Iran, Israel and the United States. The search request asks for tweets that express a stance IMPLICITLY: through sarcasm, irony, insinuation, hedging, euphemism, selective framing or a rhetorical question, so that the point has to be read between the lines. Tweets that state the position outright, and news reports on the topic, are not what the request wants. The request deliberately paraphrases names and places.

All {k} candidates below already passed a first screening. Order them from the one that best matches the request (clearly takes exactly this stance, implicitly) to the one that matches least. Judge each tweet on what it implies, not on shared words.

SEARCH REQUEST
{query}

CANDIDATES
{cands}

Return the candidate numbers in order, best first, each exactly once."""

PASS2_SCHEMA = {"type": "object", "properties": {"ranking": {"type": "array", "items": {"type": "integer"}}},
                "required": ["ranking"], "additionalProperties": False}


def best_run(prompt="implicit"):
    """Screened first stage, reordered by the pass-1 grades (implicit prompt by default)."""
    return reranked(first_stage("screen"), grades("screen", 100, "claude-sonnet-5-5", prompt), 100)


def pass2_path(model, n, effort="medium"):
    tag = "" if effort == "medium" else f"_{effort}"
    return OUT / f"tw_pass2_{TASK}_top{n}_{model.split('-')[1]}{tag}.jsonl"


def pass2(args):
    """Second pass: one call puts the pass-1 top n in a full order (resolves pass-1 grade ties)."""
    import anthropic
    corpus, queries, _ = load()
    texts = {d["_id"]: d["text"] for d in corpus}
    qtext = {q["_id"]: q["text"] for q in queries}
    run, p = best_run(), pass2_path(args.model, args.n, args.effort)
    done = {r["qid"] for r in map(json.loads, open(p))} if p.exists() else set()
    todo = [q for q in qtext if q not in done][: args.limit]
    client, lock, tot = anthropic.Anthropic(max_retries=8), threading.Lock(), [0, 0]
    cfg = {"format": {"type": "json_schema", "schema": PASS2_SCHEMA}}
    if "haiku" not in args.model:
        cfg["effort"] = args.effort

    def one(qid):
        cands = random.Random(qid).sample(run[qid][: args.n], args.n)
        body = "\n\n".join(f"[{j + 1}] {' '.join(texts[d].split())[:1000]}" for j, d in enumerate(cands))
        with client.messages.stream(
                model=args.model, max_tokens=32000, output_config=cfg,
                messages=[{"role": "user", "content": PASS2.format(query=qtext[qid], cands=body, k=args.n)}]) as st:
            m = st.get_final_message()
        if m.stop_reason != "end_turn":
            print(qid, "failed:", m.stop_reason, flush=True)
            return
        order = json.loads(next(b.text for b in m.content if b.type == "text"))["ranking"]
        ranked = list(dict.fromkeys(cands[j - 1] for j in order if 1 <= j <= args.n))
        ranked += [d for d in run[qid][: args.n] if d not in ranked]  # anything omitted keeps pass-1 order
        with lock:
            tot[0] += m.usage.input_tokens
            tot[1] += m.usage.output_tokens
            with open(p, "a") as f:
                f.write(json.dumps({"qid": qid, "order": ranked, "usage": [m.usage.input_tokens, m.usage.output_tokens]}) + "\n")

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(one, todo))
    pi, po = PRICE[args.model]
    cost = tot[0] * pi + tot[1] * po
    print(f"{len(todo)} queries; {tot[0]:,} in / {tot[1]:,} out (~${cost:.2f}, ${cost / max(1, len(todo)):.4f}/query)")


def with_pass2(run, rows):
    O = {r["qid"]: r["order"] for r in rows}
    return {q: (O[q] + [d for d in r if d not in set(O[q])]) if q in O else r for q, r in run.items()}


def reranked(base, G, k):
    return {q: sorted(r[:k], key=lambda d: (-G[q].get(d, 0), r.index(d))) + r[k:] if q in G else r
            for q, r in base.items()}


def eval_(args):
    import synth_eval as se
    print(f"{'system':44s} | nDCG@10  R@100 | seed MRR  R@10  R@100 | $/query   ({TASK})")

    def show(name, run, cost=""):
        e = evaluate(run)
        m, a, b = se.seed_metrics(run) if se.seed else (float("nan"),) * 3
        print(f"{name:44s} | {e['ndcg@10']:7.3f} {e['recall@100']:6.3f} | {m:8.3f} {a:5.3f} {b:6.3f} | {cost}", flush=True)

    for first in ("gloss", "hyde", "screen"):
        try:
            base = first_stage(first)
        except (FileNotFoundError, KeyError):
            continue
        show(f"first stage: {first}", base)
        for f in sorted(OUT.glob(f"tw_grades_{TASK}_{first}_k*.jsonl")):
            rows = list(map(json.loads, open(f)))
            if len(rows) < len(base):
                print(f"  {f.name}: {len(rows)}/{len(base)} queries graded")
                continue
            parts = f.stem.split("_")
            k, model = (parts[-3:-1] if parts[-1] == "implicit" else parts[-2:])
            model = model + ("/implicit" if parts[-1] == "implicit" else "")
            pi, po = next(v for n, v in PRICE.items() if model.split("/")[0] in n)
            cost = np.mean([u[0] * pi + u[1] * po for u in (r["usage"] for r in rows)])
            show(f"  + {model} rerank top {k[1:]}", reranked(base, {r["qid"]: r["grades"] for r in rows}, int(k[1:])),
                 f"{cost:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "eval", "pass2"])
    ap.add_argument("--n", type=int, default=20, help="pass2: how many pass-1 top results to order")
    ap.add_argument("--first", default="hyde", choices=["gloss", "hyde", "screen"])
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--model", default="claude-sonnet-5-5", choices=list(PRICE))
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--prompt", default="std", choices=["std", "implicit"])
    ap.add_argument("--limit", type=int, default=None, help="grade at most this many queries (pilots)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--final", action="store_true", help="allow the real (test-only) queries")
    a = ap.parse_args()
    if TASK == "twitter" and not a.final:
        raise SystemExit("twitter holds the real queries, which are test-only; pass --final for the frozen run")
    {"run": run, "eval": eval_, "pass2": pass2}[a.cmd](a)
