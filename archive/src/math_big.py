"""Math with a big model at query time: Sonnet query sketch -> sketch-aware first stage -> Sonnet
listwise rerank of the top K (prompt and grading from rerank.py).

First stages ("api" = needs the Sonnet query sketch):
    probes  problem-only probes + dense                                  (no API)
    psk     sketch probes + dense                                        (api)
    tax     taxonomy match + family match + probes + dense               (api)
    all     tax + sketch probes                                          (api)

    OBLIQ_TASK=math_synth python math_big.py eval                        # first stages
    OBLIQ_TASK=math_synth python math_big.py run --first all --k 50 --limit 5
Real queries (OBLIQ_TASK=math) are refused without --final: they are test-only.
"""
import argparse
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from common import TASK, evaluate, load, query_problem
from rerank import PROMPT, SCHEMA, SKETCH_NOTE, parse, render
from score import probe_scores, rrf, run_of

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "rerank"
RUNS = ROOT / "runs" / ("" if TASK == "math" else TASK)
# Query-side annotations: problem only; taxonomy and probes from problem + Sonnet query sketch.
TAGS = {"math": dict(nosk="q_qwen3-8b_nosketch", tax="q_qwen3-8b_tax", psk="q_qwen3-8b_sketch"),
        "math_synth": dict(nosk="q_synth_nosketch", tax="q_synth_tax_ssk", psk="q_synth_sketch_ssk")}[TASK]
QSKETCH = "query_sketches.jsonl" if TASK == "math" else f"query_sketches_{TASK}.jsonl"
PRICE = {"claude-sonnet-5-5": (2e-6, 10e-6), "claude-haiku-4-5": (1e-6, 5e-6), "claude-opus-5-5": (4e-6, 20e-6)}
FIRSTS = ("probes", "psk", "tax", "all")


def first_scores(name):
    from taxonomy import flat, top3
    A = lambda t: np.load(ROOT / "annotations" / f"{t}.npy")
    dense = np.load(RUNS / "qwen3-0.6b_scores.npy")
    first = rrf(probe_scores(A("qwen3-8b_nosketch"), A(TAGS["nosk"]), "cos"), dense)
    if name == "probes":
        return first
    psk = probe_scores(A("qwen3-8b_sketch"), A(TAGS["psk"]), "cos")
    if name == "psk":
        return rrf(psk, dense)
    fam = np.array([fi for fi, *_ in flat()])
    to_fam = np.eye(fam.max() + 1)[fam]
    D, Q = top3(A("qwen3-8b_tax")), top3(A(TAGS["tax"]))
    tie = (first - first.min()) / (first.max() - first.min()) * 1e-3
    parts = [Q @ D.T + tie, (Q @ to_fam) @ (D @ to_fam).T + tie, first]
    return rrf(*parts) if name == "tax" else rrf(*parts, psk)


def first_stage(name):
    corpus, queries, ex = load()
    return run_of(first_scores(name), queries, [d["_id"] for d in corpus], ex)


def sketches():
    sk = {}
    for f in ("sketches.jsonl", QSKETCH):
        for r in map(json.loads, open(ROOT / "sketches" / f)):
            sk[r["_id"]] = r["sketch"]
    return sk


def path(first, k, model):
    return OUT / f"mgrades_{TASK}_{first}_k{k}_{model.split('-')[1]}.jsonl"


def jobs(args):
    """Per query not yet graded: (query, request params, shuffled candidate ids)."""
    corpus, queries, _ = load()
    texts = {d["_id"]: d["text"] for d in corpus}
    base, sk = first_stage(args.first), sketches()
    p = path(args.first, args.k, args.model)
    done = {r["qid"] for r in map(json.loads, open(p))} if p.exists() else set()
    cfg = {"format": {"type": "json_schema", "schema": SCHEMA}}
    if "haiku" not in args.model:
        cfg["effort"] = args.effort
    out = []
    for q in [q for q in queries if q["_id"] not in done][: args.limit]:
        cands = random.Random(q["_id"]).sample(base[q["_id"]][: args.k], args.k)
        body = "\n\n".join(f"[{j + 1}] {render(texts[d], sk.get(d))}" for j, d in enumerate(cands))
        prompt = PROMPT.format(sketch_note=SKETCH_NOTE, k=len(cands), cands=body,
                               query=render(query_problem(q["text"]), sk.get(q["_id"])))
        out.append((q, dict(model=args.model, max_tokens=32000, output_config=cfg,
                            messages=[{"role": "user", "content": prompt}]), cands))
    return out


def save_row(p, qid, g, m):
    with open(p, "a") as f:
        f.write(json.dumps({"qid": qid, "grades": g, "usage": [m.usage.input_tokens, m.usage.output_tokens]}) + "\n")


def batch_state(args):
    return OUT / f"mbatch_{TASK}_{args.first}_k{args.k}_{args.model.split('-')[1]}.json"


def submit(args):
    """Message Batches (half price, same output); `collect` appends to the same grades file."""
    import anthropic
    J = jobs(args)
    b = anthropic.Anthropic().messages.batches.create(
        requests=[{"custom_id": q["_id"], "params": prm} for q, prm, _ in J])
    json.dump({"batch_id": b.id, "cands": {q["_id"]: c for q, _, c in J}}, open(batch_state(args), "w"))
    print(f"submitted {len(J)} requests as {b.id}")


def collect(args):
    import anthropic
    st = json.load(open(batch_state(args)))
    client = anthropic.Anthropic()
    b = client.messages.batches.retrieve(st["batch_id"])
    if b.processing_status != "ended":
        print(b.processing_status, b.request_counts)
        return
    p, tot, bad = path(args.first, args.k, args.model), [0, 0], []
    for r in client.messages.batches.results(st["batch_id"]):
        g = parse(r.result.message, st["cands"][r.custom_id]) if r.result.type == "succeeded" else None
        if g is None:
            bad.append(r.custom_id)
            continue
        m = r.result.message
        tot[0], tot[1] = tot[0] + m.usage.input_tokens, tot[1] + m.usage.output_tokens
        save_row(p, r.custom_id, g, m)
    pi, po = PRICE[args.model]
    print(f"collected; failed {bad}; batch cost ~${(tot[0] * pi + tot[1] * po) / 2:.2f}")


def run(args):
    import anthropic
    J = jobs(args)
    p = path(args.first, args.k, args.model)
    client, lock, tot = anthropic.Anthropic(max_retries=8), threading.Lock(), [0, 0]
    OUT.mkdir(exist_ok=True)

    def one(job):
        q, prm, cands = job
        with client.messages.stream(**prm) as st:
            m = st.get_final_message()
        g = parse(m, cands)
        if g is None:
            print(q["_id"], "failed:", m.stop_reason, flush=True)
            return
        with lock:
            tot[0] += m.usage.input_tokens
            tot[1] += m.usage.output_tokens
            save_row(p, q["_id"], g, m)

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(one, J))
    todo = J
    pi, po = PRICE[args.model]
    cost = tot[0] * pi + tot[1] * po
    print(f"{len(todo)} queries; {tot[0]:,} in / {tot[1]:,} out (~${cost:.2f}, ${cost / max(1, len(todo)):.4f}/query)")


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

    for first in FIRSTS:
        base = first_stage(first)
        show(f"first stage: {first}", base)
        for f in sorted(OUT.glob(f"mgrades_{TASK}_{first}_k*.jsonl")):
            rows = list(map(json.loads, open(f)))
            k, model = f.stem.split("_")[-2:]
            pi, po = next(v for n, v in PRICE.items() if model in n)
            cost = np.mean([u[0] * pi + u[1] * po for u in (r["usage"] for r in rows)])
            G = {r["qid"]: r["grades"] for r in rows}
            tag = "" if len(G) == len(base) else f" [{len(G)}/{len(base)} q]"
            sub = lambda run: {q: run[q] for q in G}
            if tag:
                show(f"  (same queries, first stage only){tag}", sub(base))
            show(f"  + {model} rerank top {k[1:]}{tag}", sub(reranked(base, G, int(k[1:]))), f"{cost:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "submit", "collect", "eval"])
    ap.add_argument("--first", default="all", choices=FIRSTS)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--model", default="claude-sonnet-5-5", choices=list(PRICE))
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--final", action="store_true", help="allow the real (test-only) queries")
    a = ap.parse_args()
    if TASK == "math" and not a.final:
        raise SystemExit("math holds the real queries, which are test-only; pass --final for the frozen run")
    {"run": run, "submit": submit, "collect": collect, "eval": eval_}[a.cmd](a)
