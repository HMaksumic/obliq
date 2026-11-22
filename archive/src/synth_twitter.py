"""Synthetic Twitter-Conflict queries for tuning; the real 281 queries stay untouched.

1. describe: Sonnet reads a random tweet and, if it takes a clear stance, writes a search
   description of that stance in the benchmark's style (implicit stance, names paraphrased).
2. pool:     candidates from retrievers that are not ours: dense on the description, dense
   neighbors of the seed tweet, BM25 on the seed tweet (top 30 each).
3. judge:    Sonnet grades every pooled candidate against the description; gold = seed + grade 2.

    python synth_twitter.py describe --n 300
    python synth_twitter.py pool           # GPU
    python synth_twitter.py judge
"""
import argparse
import json
import os
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "twitter"
OUT = ROOT / "data" / "twitter_synth"  # set to twitter_synth2 by --v2
MODEL = "claude-sonnet-5-5"

DESCRIBE = """Below is a tweet from a collection about the 2025-26 military conflict involving Iran, Israel and the United States. We are building search requests for a benchmark of "oblique" retrieval: each request describes a stance that the wanted tweets take, usually implicitly, so that keyword or embedding search finds them hard.

If the tweet takes a clear stance or makes a recognizable point about the conflict (including through sarcasm, irony, insinuation or a joke), write a search request that this tweet, and other tweets making the same point in different words, would satisfy. Rules for the request:
- Begin with "Find tweets where users are implicitly".
- Describe the point being made and, if relevant, how it is made (mockery, sarcasm, rhetorical questions...). Make it general enough that other tweets making the same point about the same target would match, not a paraphrase of this one tweet.
- Never name people, countries, groups or places directly: refer to them by descriptive paraphrases (for example "the American head of state", "the Levantine ally", "the Persian Gulf nation", "the narrow shipping chokepoint").
- One or two sentences, 30 to 60 words.

If the tweet is neutral news, off-topic, or too unclear to describe, set "usable" to false.

TWEET
{tweet}"""

# v2: the first set kept seed-specific details, so plain dense search found its targets far more
# easily than the real queries (~.29 vs ~.01 nDCG@10). Ask for the general stance instead.
DESCRIBE_V2 = """Below is a tweet from a collection about the 2025-26 military conflict involving Iran, Israel and the United States. We are building search requests for a benchmark of "oblique" retrieval: each request describes a stance that many tweets in the collection take, usually implicitly, so that keyword or embedding search finds them hard.

If the tweet takes a clear stance or makes a recognizable point about the conflict (including through sarcasm, irony, insinuation or a joke), identify the general stance behind it: the point that at least ten different tweets in such a collection would plausibly make, in many different ways. Then write a search request for tweets taking that general stance. Rules for the request:
- Begin with "Find tweets where users are implicitly".
- Describe the shared point and the typical ways it gets expressed, NOT this particular tweet. Leave out everything specific to it: whom it replies to or tags, its particular joke, image, numbers, quotes or wording, and any detail most tweets making the same point would not share.
- Never name people, countries, groups or places directly: refer to them by descriptive paraphrases (for example "the American head of state", "the Levantine ally", "the Persian Gulf nation", "the narrow shipping chokepoint").
- One or two sentences, 25 to 50 words.

If the tweet is neutral news, off-topic, or too unclear to describe, set "usable" to false.

TWEET
{tweet}"""

JUDGE = """You are judging candidates for a search request over tweets about the 2025-26 military conflict involving Iran, Israel and the United States. The request describes a stance the wanted tweets take, often implicitly (sarcasm, irony, insinuation), and paraphrases names and places.

Grade every candidate tweet:
2 = clearly takes the described stance, explicitly or implicitly
1 = partly or arguably
0 = does not

SEARCH REQUEST
{query}

CANDIDATES
{cands}

Return a grade for each of the {k} candidates, by number."""

DESC_SCHEMA = {"type": "object", "properties": {"usable": {"type": "boolean"}, "request": {"type": "string"}},
               "required": ["usable", "request"], "additionalProperties": False}


def corpus():
    return [json.loads(l) for l in open(SRC / "corpus.jsonl")]


def calls(fn, items, workers=8):
    lock, tot = threading.Lock(), [0, 0]

    def wrap(x):
        m = fn(x)
        with lock:
            tot[0] += m.usage.input_tokens
            tot[1] += m.usage.output_tokens
        return x, m

    with ThreadPoolExecutor(workers) as ex:
        out = list(ex.map(wrap, items))
    print(f"{len(items)} calls; {tot[0]:,} in / {tot[1]:,} out (~${tot[0] * 2e-6 + tot[1] * 10e-6:.2f})")
    return out


def text_of(m):
    return json.loads(next(b.text for b in m.content if b.type == "text"))


def describe(args):
    import anthropic
    client = anthropic.Anthropic(max_retries=8)
    seeds = random.Random(2 if args.v2 else 1).sample(corpus(), args.n)
    fn = lambda d: client.messages.create(
        model=MODEL, max_tokens=4000,
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": DESC_SCHEMA}},
        messages=[{"role": "user", "content": (DESCRIBE_V2 if args.v2 else DESCRIBE).format(tweet=d["text"])}])
    OUT.mkdir(exist_ok=True)
    with open(OUT / "described.jsonl", "w") as f:
        for d, m in calls(fn, seeds):
            r = text_of(m)
            if r["usable"]:
                req = re.sub(r"(</?br\s*/?>|[}\]\s])+$", "", r["request"].strip())  # stray trailing tokens
                f.write(json.dumps({"seed": d["_id"], "request": req}) + "\n")
    print(sum(1 for _ in open(OUT / "described.jsonl")), "usable of", args.n)


def pool(args):
    import bm25s
    import Stemmer
    import torch
    from sentence_transformers import SentenceTransformer
    C = corpus()
    ids = [d["_id"] for d in C]
    pos = {d: i for i, d in enumerate(ids)}
    rows = list(map(json.loads, open(OUT / "described.jsonl")))
    D = np.load(ROOT / "runs" / "twitter" / "qwen3_doc_emb.npy")
    model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cuda", model_kwargs={"torch_dtype": torch.float16})
    Qe = model.encode([r["request"] for r in rows], prompt_name="query", normalize_embeddings=True)
    stem = Stemmer.Stemmer("english")
    bm = bm25s.BM25()
    bm.index(bm25s.tokenize([d["text"] for d in C], stopwords="en", stemmer=stem, show_progress=False), show_progress=False)
    for r, q in zip(rows, Qe):
        s = pos[r["seed"]]
        lists = [np.argsort(-(D @ q))[:31], np.argsort(-(D @ D[s]))[:31]]
        toks = bm25s.tokenize([C[s]["text"]], stopwords="en", stemmer=stem, show_progress=False, return_ids=False)[0]
        lists.append(np.argsort(-bm.get_scores(toks))[:31])
        r["pool"] = list(dict.fromkeys(ids[i] for l in lists for i in l if i != s))
    with open(OUT / "pooled.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} queries, mean pool {np.mean([len(r['pool']) for r in rows]):.0f}")


def judge(args):
    import anthropic
    from rerank import SCHEMA
    client = anthropic.Anthropic(max_retries=8)
    text = {d["_id"]: d["text"] for d in corpus()}
    rows = list(map(json.loads, open(OUT / "pooled.jsonl")))

    def fn(r):
        cands = random.Random(r["seed"]).sample(r["pool"], len(r["pool"]))
        r["order"] = cands
        body = "\n\n".join(f"[{j + 1}] {' '.join(text[d].split())[:600]}" for j, d in enumerate(cands))
        with client.messages.stream(
                model=MODEL, max_tokens=32000,
                output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
                messages=[{"role": "user", "content": JUDGE.format(query=r["request"], cands=body, k=len(cands))}]) as st:
            return st.get_final_message()

    if not (OUT / "corpus.jsonl").exists():
        (OUT / "corpus.jsonl").symlink_to(SRC / "corpus.jsonl")
    n_pos = []
    with open(OUT / "queries.jsonl", "w") as fq, open(OUT / "qrels.tsv", "w") as fr, open(OUT / "judged.jsonl", "w") as fj:
        fr.write("query-id\tcorpus-id\tscore\n")
        for i, (r, m) in enumerate(calls(fn, rows)):
            if m.stop_reason != "end_turn":
                continue
            g = {x["id"]: x["grade"] for x in text_of(m)["grades"]}
            grades = {d: g.get(j + 1, 0) for j, d in enumerate(r["order"])}
            pos = [r["seed"]] + [d for d, v in grades.items() if v >= 2]
            qid = f"t{i:04d}"
            fq.write(json.dumps({"_id": qid, "text": r["request"]}) + "\n")
            fr.writelines(f"{qid}\t{d}\t1\n" for d in pos)
            fj.write(json.dumps({"qid": qid, "seed": r["seed"], "grades": grades}) + "\n")
            n_pos.append(len(pos))
    print(f"{len(n_pos)} queries; positives per query mean {np.mean(n_pos):.1f}, median {np.median(n_pos):.0f}")


def topup(args):
    """Judge (same prompt and model) tweets that our systems put in their top 10 but the pool never
    covered; writes topup.jsonl and qrels_full.tsv (= qrels.tsv + new grade-2 tweets)."""
    import anthropic
    from rerank import SCHEMA
    text = {d["_id"]: d["text"] for d in corpus()}
    qtext = {r["_id"]: r["text"] for r in map(json.loads, open(OUT / "queries.jsonl"))}
    judged = {r["qid"]: set(r["grades"]) | {r["seed"]} for r in map(json.loads, open(OUT / "judged.jsonl"))}
    tp = OUT / "topup.jsonl"
    for r in map(json.loads, open(tp)) if tp.exists() else []:
        judged[r["qid"]] |= set(r["grades"])
    want = json.load(open(args.want))  # {qid: [doc ids]} from the systems being compared
    rows = [{"qid": q, "order": [d for d in dict.fromkeys(ds) if d not in judged[q]]} for q, ds in want.items()]
    rows = [r for r in rows if r["order"]]
    client = anthropic.Anthropic(max_retries=8)

    def fn(r):
        body = "\n\n".join(f"[{j + 1}] {' '.join(text[d].split())[:600]}" for j, d in enumerate(r["order"]))
        return client.messages.create(
            model=MODEL, max_tokens=16000,
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": JUDGE.format(query=qtext[r["qid"]], cands=body, k=len(r["order"]))}])

    with open(tp, "a") as f:
        for r, m in calls(fn, rows):
            if m.stop_reason != "end_turn":
                continue
            g = {x["id"]: x["grade"] for x in text_of(m)["grades"]}
            f.write(json.dumps({"qid": r["qid"], "grades": {d: g.get(j + 1, 0) for j, d in enumerate(r["order"])}}) + "\n")
    lines = open(OUT / "qrels.tsv").read().splitlines()
    new = [f"{r['qid']}\t{d}\t1" for r in map(json.loads, open(tp)) for d, v in r["grades"].items() if v >= 2]
    open(OUT / "qrels_full.tsv", "w").write("\n".join(lines + new) + "\n")
    print(f"{sum(len(r['order']) for r in rows)} tweets judged; {len(new)} new positives in qrels_full.tsv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["describe", "pool", "judge", "topup"])
    ap.add_argument("--want", help="topup: JSON {qid: [doc ids]} to judge if unjudged")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--v2", action="store_true", help="general-stance requests, written to data/twitter_synth2")
    a = ap.parse_args()
    if a.v2:
        OUT = ROOT / "data" / "twitter_synth2"
    {"describe": describe, "pool": pool, "judge": judge, "topup": topup}[a.cmd](a)
