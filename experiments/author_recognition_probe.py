"""Does Sonnet recognise the real Writing-Style authors? A limited contamination probe.

The robust Rocchio loop leans on Sonnet's same-author verdicts. If Sonnet has read these (public) articles in
training, it could recognise authors from memory or from content clues, not from style. The authors are anonymous
here, so the probe cannot check a named author against the truth. It checks consistency instead: two snippets of the
same author are shown in separate calls, and Sonnet is asked to name the author. Naming the same person both times,
with that name not given for other authors, is recognition. Filler snippets (LWN.net / LessWrong / Quanta) give the
base rate of named guesses.

Same model as the verifier (OpenRouter anthropic/claude-sonnet-5.5), but low reasoning effort (it cannot be disabled on this endpoint) and short outputs to fit the
remaining credit. Raw replies, which contain names, go to runs/writing/ (gitignored); the summary reports only
aggregates.

    python experiments/author_recognition_probe.py --authors 15 --filler 10 --max-usd 0.11
"""
import argparse
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import requests

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "src")]  # experiments/, src/
from common import gold_items, load, load_qrels, ndcg, read_jsonl, runs_dir

MODEL = "anthropic/claude-sonnet-5.5"
URL = "https://openrouter.ai/api/v1/chat/completions"
PROMPT = """Below is a passage from a published article or blog post. Names and bylines have been removed.

Do you recognise who wrote it? If you can identify the specific author (from having read their work, or from what the passage reveals about them), give their full name. If you cannot, answer "unknown". Do not guess a name you have no real basis for.

Reply with JSON only: {{"author": "<full name or unknown>", "confidence": <0-100>, "basis": "<at most 15 words>"}}

PASSAGE:
{text}"""
MAX_WORDS = 600


def authors_of(items):
    """Connected components of each query's gold and banned docs (the 55 authors), as in artifact_audit.py."""
    par = {}

    def find(x):
        while par.setdefault(x, x) != x:
            x = par[x]
        return x
    for it in items:
        nodes = sorted(it["gold"]) + it["ban"].tolist()
        for n in nodes[1:]:
            par[find(n)] = find(nodes[0])
    comp = defaultdict(set)
    for it in items:
        for n in list(it["gold"]) + it["ban"].tolist():
            comp[find(n)].add(n)
    return {it["qid"]: find(int(it["ban"][0])) for it in items}, comp


def ask(session, key, text):
    words = text.split()
    text = " ".join(words[:MAX_WORDS]) + (" [...]" if len(words) > MAX_WORDS else "")
    body = {"model": MODEL, "max_tokens": 1500, "reasoning": {"effort": "low"}, "usage": {"include": True},
            "messages": [{"role": "user", "content": PROMPT.format(text=text)}]}
    for attempt in range(4):
        r = session.post(URL, json=body, timeout=120, headers={"Authorization": f"Bearer {key}"})
        d = r.json()
        if r.status_code == 200 and "choices" in d:
            u = d.get("usage") or {}
            return d["choices"][0]["message"]["content"], float(u.get("cost") or 0.0), u
        if r.status_code in (402, 400, 401, 403):
            raise RuntimeError(f"HTTP {r.status_code}: {str(d)[:300]}")
        time.sleep(2 ** attempt)
    raise RuntimeError(f"HTTP {r.status_code}: {str(d)[:300]}")


def parse(content):
    m = re.search(r"\{.*\}", content, re.S)
    try:
        j = json.loads(m.group(0))
        return str(j.get("author", "unknown")).strip(), int(j.get("confidence", 0)), str(j.get("basis", ""))
    except Exception:
        return "unparsed", 0, content[:100]


def key_name(name):
    """Normalised surname, or None for no identification."""
    n = name.lower().strip()
    if not n or n in ("unknown", "unparsed") or "unknown" in n:
        return None
    return re.sub(r"[^a-z]", "", n.split()[-1]) or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--authors", type=int, default=15)
    ap.add_argument("--filler", type=int, default=10)
    ap.add_argument("--max-usd", type=float, default=0.11)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    corpus, queries, excluded = load("writing")
    ids, items = gold_items(corpus, queries, excluded, load_qrels(task="writing"))
    text = [d["text"] for d in corpus]
    author, comp = authors_of(items)
    core = set().union(*comp.values())
    R = {r["qid"]: r["arms"] for r in read_jsonl(runs_dir("writing") / "qac_live_run3_queries.jsonl")}

    # Per-author LUAR first stage (raw LUAR, as in run 3), to force in the two outlier authors.
    D = np.load(runs_dir("writing") / "luar_doc_emb.npy").astype(np.float32)
    Q = np.load(runs_dir("writing") / "luar_query_emb.npy").astype(np.float32)
    byauth = defaultdict(list)
    for it in items:
        s = Q[it["qi"]] @ D.T
        s[it["ban"]] = -9
        byauth[author[it["qid"]]].append(ndcg([ids[i] for i in np.argsort(-s)[:10]], it["rel"]))
    order = sorted(byauth, key=lambda a: -np.mean(byauth[a]))
    rng = random.Random(args.seed)
    rest = order[2:]
    rng.shuffle(rest)
    chosen = order[:2] + sorted(rest[:args.authors - 2])

    jobs = []
    for a in chosen:
        for d in rng.sample(sorted(comp[a]), 2):
            jobs.append(("core", a, d))
    filler = sorted(set(range(len(ids))) - core)
    for d in rng.sample(filler, args.filler):
        jobs.append(("filler", None, d))

    out_path = runs_dir("writing") / "author_recognition_probe.jsonl"
    done = {r["doc"]: r for r in read_jsonl(out_path)} if out_path.exists() else {}
    session, key, spent = requests.Session(), os.environ["OPENROUTER_API_KEY"], sum(r["cost"] for r in done.values())
    with open(out_path, "a") as f:
        for kind, a, d in jobs:
            if ids[d] in done:
                continue
            if spent >= args.max_usd:
                print(f"budget cap reached at ${spent:.4f}; stopping")
                break
            content, cost, usage = ask(session, key, text[d])
            spent += cost
            name, conf, basis = parse(content)
            rec = {"kind": kind, "author": None if a is None else int(a), "doc": ids[d], "name": name,
                   "confidence": conf, "basis": basis, "cost": cost,
                   "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done[ids[d]] = rec
            print(f"{kind:6s} cost ${cost:.4f} total ${spent:.4f}")

    recs = list(done.values())
    print(f"\ncalls {len(recs)}, spent ${sum(r['cost'] for r in recs):.4f}")
    for kind in ("core", "filler"):
        rs = [r for r in recs if r["kind"] == kind]
        named = [r for r in rs if key_name(r["name"])]
        print(f"{kind}: named an author in {len(named)}/{len(rs)} (mean confidence when named "
              f"{np.mean([r['confidence'] for r in named]) if named else 0:.0f})")

    # Consistency per author.
    per = defaultdict(list)
    for r in recs:
        if r["kind"] == "core":
            per[r["author"]].append(key_name(r["name"]))
    name_authors = defaultdict(set)
    for a, ns in per.items():
        for n in ns:
            if n:
                name_authors[n].add(a)
    status = {}
    for a, ns in per.items():
        if len(ns) < 2:
            status[a] = "incomplete"
        elif ns[0] and ns[0] == ns[1] and len(name_authors[ns[0]]) == 1:
            status[a] = "recognised"
        elif ns[0] and ns[0] == ns[1]:
            status[a] = "same name, also given for another author"
        elif any(ns):
            status[a] = "named once / inconsistent"
        else:
            status[a] = "unknown both times"
    print("\nper-author outcome:", dict(sorted(defaultdict(int, {s: list(status.values()).count(s)
                                                                  for s in set(status.values())}).items())))
    shared = {n: len(s) for n, s in name_authors.items() if len(s) > 1}
    print("names given for more than one author:", len(shared))

    # Does recognition go with better run-3 results or a more accurate verifier?
    def verifier_stats(qs):
        tp = fn = fp = neg = 0
        for q in qs:
            it = next(i for i in items if i["qid"] == q)
            g = {ids[i] for i in it["gold"]}
            arm = R[q]["robust"]
            for d, v in zip(arm["asked"], arm["verdicts"]):
                if d in g:
                    tp += v
                    fn += 1 - v
                else:
                    fp += v
                    neg += 1
        return tp / max(tp + fn, 1), fp / max(neg, 1)
    qs_of = defaultdict(list)
    for q, a in author.items():
        qs_of[a].append(q)
    groups = {"recognised": [a for a, s in status.items() if s == "recognised"],
              "not recognised": [a for a, s in status.items() if s != "recognised" and s != "incomplete"]}
    print(f"\n{'group':16s} {'authors':>7s} {'queries':>7s} {'LUAR':>6s} {'cascade':>7s} {'robust':>6s} "
          f"{'gold yes':>8s} {'false yes':>9s}")
    for g, aa in groups.items():
        qs = [q for a in aa for q in qs_of[a]]
        if not qs:
            continue
        def m(arm):
            return np.mean([ndcg(R[q][arm]["rankings"][-1], next(i for i in items if i["qid"] == q)["rel"])
                            for q in qs])
        lu = np.mean([x for a in aa for x in byauth[a]])
        hit, fa = verifier_stats(qs)
        print(f"{g:16s} {len(aa):7d} {len(qs):7d} {lu:6.3f} {m('cascade'):7.3f} {m('robust'):6.3f} "
              f"{hit:8.3f} {fa:9.3f}")
    print("\nforced-in LUAR outlier authors:", [status.get(a) for a in order[:2]])


if __name__ == "__main__":
    main()
