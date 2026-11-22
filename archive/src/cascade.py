"""Retrieval cascade for oblique queries: cheap first stage to depth 10k, then local yes/no screeners of
increasing size, each reading the previous stage's top N. Query cost is set by the depths, not the corpus size.

Stage s reads the top DEPTH[s] of the stage s-1 ordering and re-orders it by RRF(previous rank, p(yes) rank).

    OBLIQ_TASK=congress_synthq python cascade.py screen --stage 1 --shard 0 --nshards 2   # GPU per shard
    OBLIQ_TASK=congress_synthq python cascade.py eval
Real query sets are refused without --final.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from common import TASK, evaluate, load, rank
from score import rrf

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / TASK
OUT = ROOT / "cascade" / TASK
REAL = ("congress", "twitter", "math", "writing")

# stage -> (judge model, how many of the previous ordering it reads)
STAGES = {1: ("Qwen/Qwen3-Reranker-0.6B", 5000), 2: ("Qwen/Qwen3-8B", 1000)}
DEPTH0 = 10000

RERANKER_SYSTEM = ('Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
                   'Note that the answer can only be "yes" or "no".')
CONGRESS_SYSTEM = ("You judge a search over US congressional hearing transcripts. The search request is someone's hazy "
                   "recollection of one moment from a hearing: it leaves out names, dates and committees, describes "
                   "the exchange in experiential terms, and may get a detail or two wrong.")
CONGRESS_INSTRUCT = ("Given someone's hazy recollection of a moment from a US congressional hearing (no names or dates, "
                     "possibly with a wrong detail or two), judge whether the transcript passage could be that moment")


def first_scores():
    L = lambda n: np.load(RUNS / f"{n}_scores.npy")
    if TASK.startswith("congress"):
        return rrf(L("qwen3-0.6b"), L("bm25"), L("hyde_dense"), L("hyde_bm25"))
    raise SystemExit(f"no first stage defined for {TASK}")


def prompt(model, query):
    """(system, head, candidate template) for the judge."""
    if "Reranker" in model:  # the model card's fixed format
        head = (f"<|im_start|>system\n{RERANKER_SYSTEM}<|im_end|>\n<|im_start|>user\n"
                f"<Instruct>: {CONGRESS_INSTRUCT}\n<Query>: {query}\n<Document>: ")
        return None, head, "{text}", "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return (CONGRESS_SYSTEM, f"RECOLLECTION\n{query}\n\nTRANSCRIPT PASSAGE\n",
            "{text}\n\nCould this passage be the moment the person is remembering? Answer Yes or No.", None)


def path(stage, shard=None, nshards=None):
    name = STAGES[stage][0].split("/")[-1]
    s = f"_s{shard}of{nshards}" if shard is not None else ""
    return OUT / f"stage{stage}_{name}_d{STAGES[stage][1]}{s}.json"


def scores(stage):
    res = {}
    for f in OUT.glob(path(stage).stem + "_s*of*.json"):
        res.update(json.load(open(f)))
    return res


def orderings(upto):
    """Ordering per query after each stage 0..upto (stops early if a stage is incomplete)."""
    corpus, queries, ex = load()
    ids = [d["_id"] for d in corpus]
    S = first_scores()
    cur = {q["_id"]: rank(S[i], ids, ex.get(q["_id"], []), k=DEPTH0) for i, q in enumerate(queries)}
    out = [cur]
    for s in range(1, upto + 1):
        P = scores(s)
        if not P:
            break
        cur = {q: r for q, r in cur.items() if q in P}  # a pilot stage may cover only a subset of queries
        n = STAGES[s][1]
        nxt = {}
        for q, r in cur.items():
            top = r[:n]
            pr = {d: i for i, d in enumerate(sorted(top, key=lambda d: -P[q][d]))}
            nxt[q] = sorted(top, key=lambda d: -(1 / (61 + pr[d]) + 1 / (61 + top.index(d)))) + r[n:]
        cur = nxt
        out.append(cur)
    return out


def screen(args):
    from qwen_rerank import Judge
    corpus, queries, _ = load()
    text = {d["_id"]: " ".join(d["text"].split())[:args.chars] for d in corpus}
    prev = orderings(args.stage - 1)
    if len(prev) < args.stage:
        raise SystemExit(f"stage {args.stage - 1} has no scores")
    prev = prev[-1]
    queries = [q for q in queries if q["_id"] in prev]
    model, n = STAGES[args.stage]
    OUT.mkdir(parents=True, exist_ok=True)
    p = path(args.stage, args.shard, args.nshards)
    res = json.load(open(p)) if p.exists() else {}
    judge = Judge(model, kv_tokens=args.kv)
    pool = queries[: args.queries] if args.queries else queries
    if args.qids:
        keep = set(json.load(open(args.qids)))
        pool = [q for q in pool if q["_id"] in keep]
    mine = [q for q in pool[args.shard::args.nshards] if q["_id"] not in res]
    t0 = time.time()
    for k, q in enumerate(mine):
        system, head, tmpl, raw_post = prompt(model, q["text"])
        cands = prev[q["_id"]][:n]
        p_yes = judge(system, head, [tmpl.format(text=text[d]) for d in cands], raw_post=raw_post)
        res[q["_id"]] = dict(zip(cands, map(float, p_yes)))
        if (k + 1) % 5 == 0 or k == 0:
            json.dump(res, open(p, "w"))
            print(f"{k + 1}/{len(mine)} queries, {(time.time() - t0) / (k + 1):.1f} s/query", flush=True)
    json.dump(res, open(p, "w"))


def eval_(args):
    from common import load_qrels
    qr = load_qrels()
    stages = orderings(max(STAGES))
    print(f"{'after stage':38s} | nDCG@10   R@10  R@100  R@1000  R@10000   ({TASK}, n={len(stages[0])})")
    names = ["0: dense+BM25+rewrite"] + [f"{s}: {STAGES[s][0].split('/')[-1]} on top {STAGES[s][1]}" for s in STAGES]
    for name, run in zip(names, stages):
        qs = [q for q in run if qr[q]]
        R = lambda k: np.mean([len(set(run[q][:k]) & set(qr[q])) / len(qr[q]) for q in qs])
        nd = evaluate({q: run[q][:100] for q in qs})["ndcg@10"]
        print(f"{name:38s} | {nd:7.3f} {R(10):6.3f} {R(100):6.3f} {R(1000):7.3f} {R(10000):8.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["screen", "eval"])
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--kv", type=int, default=40000, help="tokens per screening batch (prefix + candidates)")
    ap.add_argument("--chars", type=int, default=2500, help="passage truncation for the judge")
    ap.add_argument("--queries", type=int, default=0, help="screen only the first N queries (pilot)")
    ap.add_argument("--qids", help="JSON list of query ids to screen (pilot subset)")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    if TASK in REAL and not a.final:
        raise SystemExit(f"{TASK} holds the real queries, which are test-only; pass --final for the frozen run")
    {"screen": screen, "eval": eval_}[a.cmd](a)
