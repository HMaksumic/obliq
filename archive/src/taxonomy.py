"""Retrieval as categorization: a large model induces a meta-program taxonomy over the whole
corpus once (categorize); a cheaper model assigns every problem and query to it (classify);
retrieval ranks by shared categories, ties broken by the probes+dense first stage.

    python taxonomy.py induce                 # Opus, one call over every sketch's key idea
    python taxonomy.py classify [--queries]   # Sonnet, 20 problems per call
    python taxonomy.py eval --split dev
"""
import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from common import evaluate, load, load_qrels, query_docs

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "taxonomy"

INDUCE = """Below are {n} math problems, each summarized by the key idea of its solution. Build a taxonomy of meta-programs for them. A meta-program is the overall plan of attack a solver uses, which problems from completely different fields can share even when they look nothing alike on the surface (for example: "show an injective self-map of a finite set is surjective", "reduce to a known special-function identity and evaluate in closed form", "find an invariant preserved by every move", "construct an explicit counterexample from a degenerate case").

Requirements:
- Organize it in two levels: about 30 families, each with 3 to 10 specific meta-programs.
- Define categories by method, never by subject area. "Problems about groups" is not a meta-program; "count a finite set two ways" is.
- Each specific meta-program should plausibly cover between 5 and 60 of these problems, and should be specific enough that two problems in it really share their plan of attack.
- Give each specific meta-program a name and a one- or two-sentence definition precise enough for another model to decide membership.

PROBLEMS
{items}"""

CLASSIFY = """Below is a taxonomy of meta-programs for math problems. A meta-program is the overall plan of attack a solver uses, defined by method, not subject area.

{taxonomy}

For each problem that follows, choose the specific meta-programs (by number) that describe its solution's plan of attack, best fit first: one to three of them, and only those that really fit. Each problem comes with a model-written solution sketch, which may contain mistakes; use it as a hint, not as ground truth."""


def tax_schema():
    mp = {"type": "object", "properties": {"name": {"type": "string"}, "definition": {"type": "string"}},
          "required": ["name", "definition"], "additionalProperties": False}
    fam = {"type": "object", "properties": {"family": {"type": "string"},
                                            "meta_programs": {"type": "array", "items": mp}},
           "required": ["family", "meta_programs"], "additionalProperties": False}
    return {"type": "object", "properties": {"families": {"type": "array", "items": fam}},
            "required": ["families"], "additionalProperties": False}


CLS_SCHEMA = {"type": "object", "properties": {"items": {"type": "array", "items": {
    "type": "object", "properties": {"id": {"type": "integer"},
                                     "meta_programs": {"type": "array", "items": {"type": "integer"}}},
    "required": ["id", "meta_programs"], "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False}


def sketch_map(queries=False):
    f = "query_sketches.jsonl" if queries else "sketches.jsonl"
    return {r["_id"]: r["sketch"] for r in map(json.loads, open(ROOT / "sketches" / f))}


def key_idea(sketch):
    """First paragraph of the sketch, without its 'Key insight' label, capped at 70 words."""
    p = sketch.strip().split("\n\n")[0]
    p = re.sub(r"^\**\s*(the\s+)?key insight( is that)?\s*[:.]?\**\s*[:.]?\s*", "", p, flags=re.I)
    return " ".join(p.split()[:70])


def induce(args):
    import anthropic
    corpus, _, _ = load()
    sk = sketch_map()
    items = "\n".join(f"- {key_idea(sk[d['_id']]) if d['_id'] in sk else ' '.join(d['text'].split()[:60])}"
                      for d in corpus)
    client = anthropic.Anthropic(max_retries=5)
    t = time.time()
    with client.messages.stream(
            model="claude-opus-5-5", max_tokens=64000,
            output_config={"effort": "high", "format": {"type": "json_schema", "schema": tax_schema()}},
            messages=[{"role": "user", "content": INDUCE.format(n=len(corpus), items=items)}]) as st:
        m = st.get_final_message()
    assert m.stop_reason == "end_turn", m.stop_reason
    tax = json.loads(next(b.text for b in m.content if b.type == "text"))
    OUT.mkdir(exist_ok=True)
    json.dump(tax, open(OUT / "taxonomy.json", "w"), indent=1)
    n = sum(len(f["meta_programs"]) for f in tax["families"])
    u = m.usage
    print(f"{len(tax['families'])} families, {n} meta-programs; {u.input_tokens:,} in / "
          f"{u.output_tokens:,} out (~${u.input_tokens * 4e-6 + u.output_tokens * 20e-6:.2f}), "
          f"{time.time() - t:.0f}s")


def flat():
    """[(family index, family, name, definition)] in numbering order (1-based ids)."""
    tax = json.load(open(OUT / "taxonomy.json"))
    return [(fi, f["family"], mp["name"], mp["definition"])
            for fi, f in enumerate(tax["families"]) for mp in f["meta_programs"]]


def render_taxonomy():
    lines, last = [], None
    for i, (fi, fam, name, dfn) in enumerate(flat(), 1):
        if fi != last:
            lines.append(f"\n## {fam}")
            last = fi
        lines.append(f"{i}. {name}: {dfn}")
    return "\n".join(lines).strip()


def classify(args):
    import anthropic
    if args.queries:
        docs, sk, name = query_docs(), sketch_map(queries=True), "queries"
    else:
        docs, sk, name = load()[0], sketch_map(), "corpus"
    path = OUT / f"labels_{name}.jsonl"
    done = {r["_id"] for r in map(json.loads, open(path))} if path.exists() else set()
    todo = [d for d in docs if d["_id"] not in done]
    batches = [todo[i: i + 20] for i in range(0, len(todo), 20)]
    print(f"{name}: {len(todo)} to classify in {len(batches)} calls", flush=True)
    system = [{"type": "text", "text": CLASSIFY.format(taxonomy=render_taxonomy()),
               "cache_control": {"type": "ephemeral"}}]
    client = anthropic.Anthropic(max_retries=5)

    def one(batch):
        body = "\n\n".join(
            f"[{j + 1}] {d['text'].strip()[:2000]}\n<sketch>\n{sk.get(d['_id'], '(none)')}\n</sketch>"
            for j, d in enumerate(batch))
        m = client.messages.create(
            model="claude-sonnet-5-5", max_tokens=8000, system=system,
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": CLS_SCHEMA}},
            messages=[{"role": "user", "content": f"PROBLEMS\n\n{body}"}])
        if m.stop_reason != "end_turn":
            return [], m.usage
        got = {x["id"]: x["meta_programs"] for x in json.loads(m.content[-1].text)["items"]}
        return [{"_id": d["_id"], "mp": got.get(j + 1, [])} for j, d in enumerate(batch)], m.usage

    cost = 0.0
    with ThreadPoolExecutor(args.threads) as ex, open(path, "a") as f:
        for n, (recs, u) in enumerate(ex.map(one, batches), 1):
            for r in recs:
                f.write(json.dumps(r) + "\n")
            f.flush()
            cache_read = u.cache_read_input_tokens or 0
            cache_write = u.cache_creation_input_tokens or 0
            cost += (u.input_tokens * 2 + cache_read * 0.2 + cache_write * 2.5 + u.output_tokens * 10) / 1e6
            if n % 10 == 0 or n == len(batches):
                print(f"{n}/{len(batches)} calls, ~${cost:.2f}", flush=True)


def labels(name, n_mp):
    """Weighted category vectors: best fit 1, then 1/2, 1/3. Unknown ids are dropped."""
    L = {}
    for r in map(json.loads, open(OUT / f"labels_{name}.jsonl")):
        v = np.zeros(n_mp)
        for rank, c in enumerate([c for c in r["mp"] if 1 <= c <= n_mp][:3]):
            v[c - 1] = max(v[c - 1], 1 / (rank + 1))
        L[r["_id"]] = v
    return L


def top3(P):
    """Qwen p(yes) matrix -> the same weighted best-3 vectors as the Sonnet labels."""
    V = np.zeros_like(P)
    order = np.argsort(-P, 1)[:, :3]
    for r in range(3):
        V[np.arange(len(P)), order[:, r]] = 1 / (r + 1)
    return V


def matrices(source, doc_ids, queries, n_mp, qtag="q_qwen3-8b_tax"):
    if source == "sonnet":
        Ld, Lq = labels("corpus", n_mp), labels("queries", n_mp)
        D = np.stack([Ld.get(d, np.zeros(n_mp)) for d in doc_ids])
        Q = np.stack([Lq.get(q["_id"], np.zeros(n_mp)) for q in queries])
        return D, Q, np.array([d in Ld for d in doc_ids])
    P = np.load(ROOT / "annotations" / "qwen3-8b_tax.npy")
    PQ = np.load(ROOT / "annotations" / f"{qtag}.npy")
    if source == "qwen-top3":
        return top3(P), top3(PQ), np.ones(len(doc_ids), bool)
    return P, PQ, np.ones(len(doc_ids), bool)  # qwen-soft: raw p(yes)


def best_scores(dense="qwen3-0.6b", qtag="q_qwen3-8b_tax"):
    """The chosen dev config: meta-program match + family match + first stage, fused by RRF.
    The default qtag classifies queries from problem + Sonnet query sketch (an API call per query);
    "q_qwen3-8b_tax_nosk" classifies from the problem alone."""
    from score import probe_scores, rrf
    corpus, queries, _ = load()
    F = flat()
    fam_of = np.array([fi for fi, *_ in F])
    to_fam = np.zeros((len(F), fam_of.max() + 1))
    to_fam[np.arange(len(F)), fam_of] = 1
    D, Q, _ = matrices("qwen-top3", [d["_id"] for d in corpus], queries, len(F), qtag)
    A = lambda t: np.load(ROOT / "annotations" / f"{t}.npy")
    dense = np.load(ROOT / "runs" / f"{dense}_scores.npy")
    first = rrf(probe_scores(A("qwen3-8b_nosketch"), A("q_qwen3-8b_nosketch"), "cos"), dense)
    tie = (first - first.min()) / (first.max() - first.min()) * 1e-3
    return rrf(Q @ D.T + tie, (Q @ to_fam) @ (D @ to_fam).T + tie, first)


def eval_(args):
    from rerank import paired
    from rerank2 import split
    from score import normalize, probe_scores, rrf, run_of
    corpus, queries, excluded = load()
    doc_ids = [d["_id"] for d in corpus]
    F = flat()
    fam_of = np.array([fi for fi, *_ in F])
    to_fam = np.zeros((len(F), fam_of.max() + 1))
    to_fam[np.arange(len(F)), fam_of] = 1
    D, Q, has = matrices(args.source, doc_ids, queries, len(F))
    if args.subset:  # only the problems Sonnet labeled, for a like-for-like classifier comparison
        has &= matrices("sonnet", doc_ids, queries, len(F))[2]
    print(f"{args.source}: {has.sum()} docs; primary meta-programs used "
          f"{len(set(D[has].argmax(1)))} of {len(F)}")

    A = lambda t: np.load(ROOT / "annotations" / f"{t}.npy")
    dense = np.load(ROOT / "runs" / "qwen3-0.6b_scores.npy")
    first = rrf(probe_scores(A("qwen3-8b_nosketch"), A("q_qwen3-8b_nosketch"), "cos"), dense)
    # Category match dominates; the first stage only orders docs within the same match score.
    tie = (first - first.min()) / (first.max() - first.min()) * 1e-3
    if args.source == "qwen-soft":
        S_mp = normalize(Q) @ normalize(D).T
        S_fam = normalize(Q @ to_fam) @ normalize(D @ to_fam).T
    else:
        S_mp, S_fam = Q @ D.T, (Q @ to_fam) @ (D @ to_fam).T
    systems = {
        "first stage": first,
        "meta-program match": S_mp + tie,
        "family match": S_fam + tie,
        "meta-program, then family": S_mp + 1e-2 * S_fam + tie,
        "meta-program + first stage RRF": rrf(S_mp + tie, first),
        "mp + family + first stage RRF": rrf(S_mp + tie, S_fam + tie, first),
    }
    systems = {k: np.where(has, S, -np.inf) for k, S in systems.items()}
    qids = set(split()[args.split]) if args.split != "all" else {q["_id"] for q in queries}
    qrels = load_qrels()
    runs = {k: {q: r for q, r in run_of(S, queries, doc_ids, excluded).items() if q in qids}
            for k, S in systems.items()}
    print(f"split {args.split} ({len(qids)} queries)")
    for k, r in runs.items():
        e = evaluate(r)
        print(f"{k:32s} nDCG@10 {e['ndcg@10']:.3f}  R@100 {e['recall@100']:.3f}  "
              f"pool nDCG@10 {evaluate(r, 'qrels_pool.tsv')['ndcg@10']:.3f}")
    for k in list(runs)[1:]:
        m, lo, hi, w, l = paired(runs[k], runs["first stage"], qrels)
        print(f"{k} - first stage: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  wins/losses {w}/{l}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["induce", "classify", "eval"])
    ap.add_argument("--queries", action="store_true")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--source", default="qwen-top3", choices=["sonnet", "qwen-top3", "qwen-soft"])
    ap.add_argument("--subset", action="store_true", help="restrict to Sonnet-labeled docs")
    a = ap.parse_args()
    {"induce": induce, "classify": classify, "eval": eval_}[a.cmd](a)
