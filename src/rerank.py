"""Idea #3: LLM listwise rerank of the first-stage top-K (probes cos + dense RRF, no sketches).

One Sonnet call per query sees the query and K candidates (shuffled, so the first-stage order
can't anchor it) and grades each 0-3 on sharing the query's core insight. Final order: grade,
then first-stage rank; ranks below K keep the first-stage order.

    python rerank.py pilot  --variant sketch --n 5      # direct calls, sanity check
    python rerank.py submit --variant sketch            # Message Batches, all queries
    python rerank.py status --variant sketch
    python rerank.py collect --variant sketch
    python rerank.py eval   --variant sketch nosketch
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np

from common import evaluate, load, load_qrels, ndcg, query_problem
from score import probe_scores, rrf, run_of

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "rerank"
MODEL = "claude-sonnet-5-5"
K = 50

PROMPT = """You are judging a math retrieval task. Given a query problem, find other problems that require the same core reasoning pattern: the same "aha moment" or key insight, even if they come from a different area of mathematics or use different vocabulary. Surface topic does not matter; the decisive idea in the solution does.

Grade every candidate:
3 = the decisive insight of the solution is the same as the query's
2 = the solutions share a central technique, but the key insight differs somewhat
1 = some secondary step or technique in common
0 = the solutions turn on different ideas
{sketch_note}
QUERY
{query}

CANDIDATES
{cands}

Return a grade for each of the {k} candidates, by number."""

SKETCH_NOTE = ("\nEach problem comes with a solution sketch written by a model. It may contain mistakes, "
               "so use it as a hint about the solution, not as ground truth.\n")

SCHEMA = {
    "type": "object",
    "properties": {"grades": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "integer"}, "grade": {"type": "integer"}},
        "required": ["id", "grade"], "additionalProperties": False}}},
    "required": ["grades"], "additionalProperties": False,
}


def first_stage():
    """Problem-only probes (cos) fused with dense: the best no-API-per-query run."""
    corpus, queries, excluded = load()
    doc_ids = [d["_id"] for d in corpus]
    D = np.load(ROOT / "annotations" / "qwen3-8b_nosketch.npy")
    Q = np.load(ROOT / "annotations" / "q_qwen3-8b_nosketch.npy")
    dense = np.load(ROOT / "runs" / "qwen3-0.6b_scores.npy")
    return run_of(rrf(probe_scores(D, Q, "cos"), dense), queries, doc_ids, excluded)


def sketches():
    sk = {}
    for f in ("sketches.jsonl", "query_sketches.jsonl"):
        for l in open(ROOT / "sketches" / f):
            r = json.loads(l)
            sk[r["_id"]] = r["sketch"]
    return sk


def render(text, sketch):
    s = text.strip()[:3000]
    return s + (f"\n<sketch>\n{sketch}\n</sketch>" if sketch else "")


def build(variant):
    """Per query: (prompt, shuffled candidate ids)."""
    corpus, queries, _ = load()
    texts = {d["_id"]: d["text"] for d in corpus}
    run = first_stage()
    sk = sketches() if variant == "sketch" else {}
    out = {}
    for q in queries:
        cands = run[q["_id"]][:K]
        cands = random.Random(q["_id"]).sample(cands, len(cands))
        body = "\n\n".join(f"[{j + 1}] {render(texts[d], sk.get(d))}" for j, d in enumerate(cands))
        prompt = PROMPT.format(
            sketch_note=SKETCH_NOTE if sk else "", k=len(cands), cands=body,
            query=render(query_problem(q["text"]), sk.get(q["_id"])))
        out[q["_id"]] = (prompt, cands)
    return out


EFFORT = "medium"


def params(prompt):
    return dict(model=MODEL, max_tokens=32000,
                output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
                messages=[{"role": "user", "content": prompt}])


def parse(msg, cands):
    if msg.stop_reason != "end_turn":
        return None
    text = next((b.text for b in msg.content if b.type == "text"), "")
    g = {x["id"]: x["grade"] for x in json.loads(text)["grades"]}
    return {d: g.get(j + 1, 0) for j, d in enumerate(cands)}


def save(variant, grades, tin, tout, batch):
    OUT.mkdir(exist_ok=True)
    json.dump(grades, open(OUT / f"grades_{variant}.json", "w"))
    cost = (tin * 2e-6 + tout * 10e-6) / (2 if batch else 1)
    print(f"{len(grades)} queries graded; {tin:,} in / {tout:,} out tokens (~${cost:.2f})")


def pilot(args):
    import time
    from concurrent.futures import ThreadPoolExecutor

    import anthropic
    client = anthropic.Anthropic(max_retries=5)
    jobs = list(build(args.variant).items())[: args.n]

    def one(job):
        qid, (prompt, cands) = job
        t = time.time()
        with client.messages.stream(**params(prompt)) as st:
            m = st.get_final_message()
        return qid, parse(m, cands), m.usage, time.time() - t

    grades, tin, tout = {}, 0, 0
    with ThreadPoolExecutor(8) as ex:
        for qid, g, u, dt in ex.map(one, jobs):
            tin, tout = tin + u.input_tokens, tout + u.output_tokens
            if g is None:
                print(f"{qid}: failed")
                continue
            grades[qid] = g
            print(f"{qid}: {dt:.0f}s, {u.input_tokens} in / {u.output_tokens} out, "
                  f"grade counts {np.bincount(list(g.values()), minlength=4)}")
    save(f"{args.variant}_{EFFORT}_pilot", grades, tin, tout, batch=False)


def state(variant):
    return OUT / f"batch_{variant}.json"


def submit(args):
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    jobs = build(args.variant)
    reqs = [Request(custom_id=qid, params=MessageCreateParamsNonStreaming(**params(p)))
            for qid, (p, _) in jobs.items()]
    b = anthropic.Anthropic().messages.batches.create(requests=reqs)
    OUT.mkdir(exist_ok=True)
    json.dump({"batch_id": b.id, "cands": {q: c for q, (_, c) in jobs.items()}},
              open(state(args.variant), "w"))
    print(f"submitted {len(reqs)} requests as {b.id}")


def status(args):
    import anthropic
    b = anthropic.Anthropic().messages.batches.retrieve(json.load(open(state(args.variant)))["batch_id"])
    print(b.processing_status, b.request_counts)


def collect(args):
    import anthropic
    st = json.load(open(state(args.variant)))
    grades, tin, tout, bad = {}, 0, 0, []
    client = anthropic.Anthropic()  # keep a reference: a temporary client closes mid-stream
    for r in client.messages.batches.results(st["batch_id"]):
        if r.result.type != "succeeded":
            bad.append((r.custom_id, r.result.type))
            continue
        m = r.result.message
        tin, tout = tin + m.usage.input_tokens, tout + m.usage.output_tokens
        g = parse(m, st["cands"][r.custom_id])
        if g is None:
            bad.append((r.custom_id, m.stop_reason))
        else:
            grades[r.custom_id] = g
    print("failed:", bad)
    save(args.variant, grades, tin, tout, batch=True)


def reranked(base, grades):
    """Grade first, then first-stage rank. Queries without grades keep the first stage."""
    out = {}
    for q, ids in base.items():
        g = grades.get(q)
        if not g:
            out[q] = ids
            continue
        top = sorted(ids[:K], key=lambda d: (-g.get(d, 0), ids.index(d)))
        out[q] = top + ids[K:]
    return out


def paired(a, b, qrels, n=10000):
    qs = sorted(q for q in a if q in qrels)
    x = np.array([ndcg(a[q], qrels[q]) - ndcg(b[q], qrels[q]) for q in qs])
    bs = np.random.default_rng(0).choice(x, (n, len(x))).mean(1)
    return x.mean(), *np.percentile(bs, [2.5, 97.5]), (x > 0).sum(), (x < 0).sum()


def eval_(args):
    corpus, queries, excluded = load()
    doc_ids = [d["_id"] for d in corpus]
    base = first_stage()
    dense = run_of(np.load(ROOT / "runs" / "qwen3-0.6b_scores.npy"), queries, doc_ids, excluded)
    runs = {"dense": dense, "probes+dense (first stage)": base}
    for v in args.variant:
        f = OUT / f"grades_{v}.json"
        if f.exists():
            g = json.load(open(f))
            # Pilots cover a few queries; score just those so the numbers compare.
            runs[f"rerank:{v}"] = reranked(base, g)
            if len(g) < len(queries):
                runs = {k: {q: r[q] for q in g} for k, r in runs.items()}
    print(f"{'system':30s} gold nDCG@10  R@100 | pool nDCG@10 (n={len(next(iter(runs.values())))})")
    for name, run in runs.items():
        g, p = evaluate(run), evaluate(run, "qrels_pool.tsv")
        print(f"{name:30s} {g['ndcg@10']:11.3f} {g['recall@100']:6.3f} | {p['ndcg@10']:11.3f}")
    qrels = load_qrels()
    names = list(runs)
    for i, a in enumerate(names[2:], 2):
        for b in names[:i]:
            m, lo, hi, w, l = paired(runs[a], runs[b], qrels)
            print(f"{a} - {b}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  wins/losses {w}/{l}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pilot", "submit", "status", "collect", "eval"])
    ap.add_argument("--variant", nargs="+", default=["sketch"])
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--effort", default="medium")
    a = ap.parse_args()
    EFFORT = a.effort
    if a.cmd != "eval":
        assert len(a.variant) == 1
        a.variant = a.variant[0]
    {"pilot": pilot, "submit": submit, "status": status, "collect": collect, "eval": eval_}[a.cmd](a)
