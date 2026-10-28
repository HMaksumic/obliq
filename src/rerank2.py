"""Reranker experiments on a fixed dev/test split of the 151 queries.

Variants are tuned on the 50 dev queries only; the 101 test queries are run once per variant
we keep. Results are appended per query to rerank/{variant}.jsonl, so a rerun resumes.

    python rerank2.py run  --variant reason --split dev
    python rerank2.py eval --variant grade reason --split dev
"""
import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from common import evaluate, load, load_qrels, query_problem
from rerank import K, SCHEMA as GRADE_SCHEMA, first_stage, paired, parse, render, reranked, sketches

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "rerank"
PRICE = {"claude-sonnet-5-5": (2e-6, 10e-6), "claude-opus-5-5": (4e-6, 20e-6)}

TASK = """You are judging a math retrieval task. Given a query problem, the goal is to find other problems that require the same core reasoning pattern: the same "aha moment" or key insight, even if they come from a different area of mathematics or use different vocabulary. Surface topic does not matter; the decisive idea in the solution does.

Each problem comes with a solution sketch written by a model. It may contain mistakes, so use it as a hint about the solution, not as ground truth."""

REASON = TASK + """

First, state in one or two sentences the key insight that cracks the query problem, at a level of abstraction that would transfer to other areas of mathematics.

Then, for every candidate in order: state its own key insight in one short sentence, say in one short sentence whether and how it matches the query's, and grade it 0-10:
10 = the same decisive insight, just in different clothing
7 = the same central technique carries the solution, with a somewhat different twist
4 = a shared important step, but the decisive idea differs
1 = only a minor or routine step in common
0 = unrelated ideas
Use the whole scale; most candidates should score low.

QUERY
{query}

CANDIDATES
{cands}"""


META = """You are judging a math retrieval task. The benchmark groups problems by meta-program: the overall plan of attack a solver uses, at the level a strong student would name when asked "what kind of problem is this and how do you go after it?" Problems in one group can come from different fields and look nothing alike on the surface. A group is broader than a single trick: for example, "evaluate an explicit series or integral in closed form by reducing it to known constants and special-function identities" is one meta-program, whichever identities each problem ends up using.

Each problem comes with a solution sketch written by a model. It may contain mistakes, so use it as a hint about the solution, not as ground truth.

First, name the query's meta-program in one sentence, general enough to cover other problems solved by the same plan of attack.

Then, for every candidate in order: name its meta-program in one short sentence, say in one short sentence whether it is the same plan of attack as the query's, and grade it 0-10:
10 = clearly the same meta-program
7 = probably the same meta-program
4 = related plan of attack, but probably a different group
1 = only shares a routine step
0 = a different kind of problem altogether

QUERY
{query}

CANDIDATES
{cands}"""


GROUP = """You are helping with a math retrieval task. The benchmark groups problems by meta-program: the overall plan of attack a solver uses, which problems from different fields can share even when they look nothing alike on the surface.

Each problem comes with a solution sketch written by a model. It may contain mistakes, so use it as a hint about the solution, not as ground truth.

Below are a query problem and {k} candidate problems. Sort the query and the candidates into groups by meta-program, the way the benchmark would: put problems together when a solver would attack them with the same overall plan. Every candidate goes in exactly one group, and a group may hold a single problem. The query's group is marked by relation 3.

For each group, give a short label naming its meta-program, its members, and its relation to the query's group:
3 = this is the query's group
2 = a closely neighbouring meta-program
1 = a loosely related one
0 = unrelated

QUERY
{query}

CANDIDATES
{cands}"""


def group_schema():
    grp = {"type": "object", "properties": {
        "label": {"type": "string"}, "relation": {"type": "integer"},
        "members": {"type": "array", "items": {"type": "integer"}}},
        "required": ["label", "relation", "members"], "additionalProperties": False}
    return {"type": "object", "properties": {
        "query_meta_program": {"type": "string"}, "groups": {"type": "array", "items": grp}},
        "required": ["query_meta_program", "groups"], "additionalProperties": False}


def reason_schema():
    item = {"type": "object", "properties": {
        "id": {"type": "integer"}, "key_insight": {"type": "string"},
        "match": {"type": "string"}, "grade": {"type": "integer"}},
        "required": ["id", "key_insight", "match", "grade"], "additionalProperties": False}
    return {"type": "object", "properties": {
        "query_insight": {"type": "string"}, "candidates": {"type": "array", "items": item}},
        "required": ["query_insight", "candidates"], "additionalProperties": False}


VARIANTS = {
    "reason": dict(model="claude-sonnet-5-5", effort="medium"),
    "reason-opus": dict(model="claude-opus-5-5", effort="medium"),
    "meta": dict(model="claude-sonnet-5-5", effort="medium", prompt=META),
    # rerank.py's quick 0-3 grader over a bigger pool from a higher-recall first stage.
    "grade-idf100": dict(model="claude-sonnet-5-5", effort="medium", style="grade",
                         first="idf-sketch", k=100, chunk=50),
    # Same grader and pool as the original run, with Opus as the judge.
    "grade-opus": dict(model="claude-opus-5-5", effort="medium", style="grade"),
    # In-context clustering: sort query + candidates into meta-program groups.
    # Stacked: the original 0-3 grader over the taxonomy first stage's top 50.
    "grade-tax": dict(model="claude-sonnet-5-5", effort="medium", style="grade", first="taxonomy"),
    "group": dict(model="claude-sonnet-5-5", effort="medium", style="group", prompt=GROUP),
}


def first_stage_of(name):
    if name == "fusion":
        return first_stage()
    if name == "taxonomy":
        from score import run_of
        from taxonomy import best_scores
        corpus, queries, excluded = load()
        return run_of(best_scores(), queries, [d["_id"] for d in corpus], excluded)
    from score import probe_scores, rrf, run_of
    corpus, queries, excluded = load()
    D = np.load(ROOT / "annotations" / "qwen3-8b_sketch.npy")
    Q = np.load(ROOT / "annotations" / "q_qwen3-8b_sketch.npy")
    dense = np.load(ROOT / "runs" / "qwen3-0.6b_scores.npy")
    return run_of(rrf(probe_scores(D, Q, "idf"), dense), queries, [d["_id"] for d in corpus], excluded)


def split():
    f = OUT / "split.json"
    if not f.exists():
        _, queries, _ = load()
        qids = sorted(q["_id"] for q in queries)
        random.Random(0).shuffle(qids)
        json.dump({"dev": sorted(qids[:50]), "test": sorted(qids[50:])}, open(f, "w"), indent=1)
    return json.load(open(f))


def jobs(qids, prompt=REASON, first="fusion", k=K, chunk=None):
    """One job per (query, chunk of shuffled candidates)."""
    corpus, queries, _ = load()
    texts = {d["_id"]: d["text"] for d in corpus}
    run, sk = first_stage_of(first), sketches()
    if prompt is None:  # rerank.py's 0-3 grade prompt
        from rerank import PROMPT, SKETCH_NOTE
    for q in queries:
        if q["_id"] not in qids:
            continue
        allc = random.Random(q["_id"]).sample(run[q["_id"]][:k], k)
        for c0 in range(0, k, chunk or k):
            cands = allc[c0: c0 + (chunk or k)]
            body = "\n\n".join(f"[{j + 1}] {render(texts[d], sk.get(d))}" for j, d in enumerate(cands))
            qtext = render(query_problem(q["text"]), sk.get(q["_id"]))
            if prompt is None:
                p = PROMPT.format(sketch_note=SKETCH_NOTE, k=len(cands), cands=body, query=qtext)
            else:
                p = prompt.format(query=qtext, cands=body, k=len(cands))
            yield f"{q['_id']}#{c0}", p, cands


def run(args):
    import anthropic
    cfg = VARIANTS[args.variant]
    path = OUT / f"{args.variant}.jsonl"
    done = {json.loads(l)["qid"] for l in open(path)} if path.exists() else set()
    grade = cfg.get("style") == "grade"
    group = cfg.get("style") == "group"
    todo = [j for j in jobs(set(split()[args.split]), None if grade else cfg.get("prompt", REASON),
                            cfg.get("first", "fusion"), cfg.get("k", K), cfg.get("chunk"))
            if j[0] not in done]
    print(f"{args.variant}: {len(todo)} queries to run ({len(done)} done)", flush=True)
    client = anthropic.Anthropic(max_retries=5)
    pin, pout = PRICE[cfg["model"]]

    def one(job):
        qid, prompt, cands = job
        t = time.time()
        with client.messages.stream(
                model=cfg["model"], max_tokens=64000,
                output_config={"effort": cfg["effort"],
                               "format": {"type": "json_schema",
                                          "schema": GRADE_SCHEMA if grade else
                                          group_schema() if group else reason_schema()}},
                messages=[{"role": "user", "content": prompt}]) as st:
            m = st.get_final_message()
        rec = {"qid": qid, "stop": m.stop_reason, "in": m.usage.input_tokens,
               "out": m.usage.output_tokens, "sec": round(time.time() - t, 1)}
        if m.stop_reason == "end_turn" and grade:
            rec["grades"] = parse(m, cands)
        elif m.stop_reason == "end_turn" and group:
            r = json.loads(next(b.text for b in m.content if b.type == "text"))
            rel = {}
            for gr in r["groups"]:
                for j in gr["members"]:
                    rel[j] = max(rel.get(j, 0), gr["relation"])
            rec["grades"] = {d: rel.get(j + 1, 0) for j, d in enumerate(cands)}
            rec["groups"] = r
        elif m.stop_reason == "end_turn":
            r = json.loads(next(b.text for b in m.content if b.type == "text"))
            g = {c["id"]: c for c in r["candidates"]}
            rec["query_insight"] = r["query_insight"]
            rec["grades"] = {d: g.get(j + 1, {}).get("grade", 0) for j, d in enumerate(cands)}
            rec["notes"] = {d: g.get(j + 1, {}) for j, d in enumerate(cands)}
        return rec

    cost = 0.0
    with ThreadPoolExecutor(args.threads) as ex, open(path, "a") as f:
        for rec in ex.map(one, todo):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            cost += rec["in"] * pin + rec["out"] * pout
            print(f"{rec['qid']}: {rec['stop']} {rec['sec']:.0f}s {rec['out']} out tok, "
                  f"running cost ${cost:.2f}", flush=True)


def grades_of(variant):
    if variant == "grade":  # the first listwise 0-3 run (rerank.py, with sketches)
        return json.load(open(OUT / "grades_sketch.json"))
    recs = [json.loads(l) for l in open(OUT / f"{variant}.jsonl")]
    cfg = VARIANTS.get(variant, {})
    nchunk = -(-cfg.get("k", K) // (cfg.get("chunk") or cfg.get("k", K)))
    out, seen = {}, {}
    for r in recs:
        if "grades" not in r:
            continue
        q = r["qid"].split("#")[0]
        out.setdefault(q, {}).update(r["grades"])
        seen[q] = seen.get(q, 0) + 1
    return {q: g for q, g in out.items() if seen[q] == nchunk}  # only fully graded queries


def eval_(args):
    qids = set(split()[args.split])
    bases = {f: first_stage_of(f) for f in ("fusion", "idf-sketch", "taxonomy")}
    runs = {"first stage": bases["fusion"], "first: idf-sketch": bases["idf-sketch"],
            "first: taxonomy": bases["taxonomy"]}
    for v in args.variant:
        cfg = VARIANTS.get(v, {})
        base, k, G = bases[cfg.get("first", "fusion")], cfg.get("k", K), grades_of(v)
        # Grade first, then first-stage rank; below k keeps the first-stage order.
        runs[v] = {q: sorted(ids[:k], key=lambda d: (-G[q].get(d, 0), ids.index(d))) + ids[k:]
                   if q in G else ids for q, ids in base.items()}
    # Compare only queries every variant has finished.
    common = qids.intersection(*[set(grades_of(v)) for v in args.variant])
    runs = {k: {q: r[q] for q in common} for k, r in runs.items()}
    print(f"split {args.split}: {len(common)} of {len(qids)} queries")
    print(f"{'system':16s} gold nDCG@10 | pool nDCG@10")
    for k, r in runs.items():
        print(f"{k:16s} {evaluate(r)['ndcg@10']:11.3f} | {evaluate(r, 'qrels_pool.tsv')['ndcg@10']:11.3f}")
    qrels = load_qrels()
    names = list(runs)
    for i in range(3, len(names)):
        for b in names[:i]:
            m, lo, hi, w, l = paired(runs[names[i]], runs[b], qrels)
            print(f"{names[i]} - {b}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  wins/losses {w}/{l}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "eval"])
    ap.add_argument("--variant", nargs="+", required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "run":
        assert len(a.variant) == 1
        a.variant = a.variant[0]
        run(a)
    else:
        eval_(a)
