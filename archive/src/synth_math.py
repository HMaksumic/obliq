"""Synthetic Math queries for tuning, so the real 151 queries stay untouched until test time.

Each query is built from a random corpus problem (the seed) and its official solution: Sonnet
names the key insight and writes a new problem from a different area that needs the same
insight. The seed is the single known positive, so labels never come from our own retrievers.
Written as an OBLIQ task directory (data/math_synth), sharing the Math corpus.

    python synth_math.py --n 5                 # pilot, direct calls
    python synth_math.py --n 200 --submit      # remaining seeds via Message Batches (half price)
    python synth_math.py --n 200 --collect
"""
import argparse
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic

ROOT = Path(__file__).resolve().parent.parent
SRC, OUT = ROOT / "data" / "math", ROOT / "data" / "math_synth"
TEMPLATE = ("Given the following mathematical problem:\n\n{problem}\n\nFind other mathematical problems that "
            "require the same core reasoning pattern — the same \"aha moment\" or eureka insight — even if they "
            "come from completely different areas of mathematics or use entirely different surface vocabulary.")

PROMPT = """Below is a competition math problem and its official solution.

1. Name the area of mathematics of the original problem (for example: real analysis, number theory, combinatorics, linear algebra, geometry, probability).
2. State the key insight of the solution: the decisive idea that cracks it, in one or two sentences, at the level of a general problem-solving strategy rather than this problem's details.
3. Choose a DIFFERENT area from that list (not the original's area and not a close neighbor of it) and write a NEW problem in it whose solution turns on that same key insight. It must be a genuine, well-posed, solvable problem stated cleanly in the style of a competition or journal problem: not a paraphrase, special case or generalization of the original, no reuse of its objects, and no mention of the insight or hint at the method. Work out privately that it is correct before writing it; the final statement must be complete and polished, never a draft.
4. Set "ok" to false if you could not produce such a problem.

PROBLEM
{problem}

OFFICIAL SOLUTION
{solution}"""

SCHEMA = {"type": "object", "properties": {
    "original_area": {"type": "string"}, "key_insight": {"type": "string"}, "new_area": {"type": "string"},
    "new_problem": {"type": "string"}, "ok": {"type": "boolean"}},
    "required": ["original_area", "key_insight", "new_area", "new_problem", "ok"], "additionalProperties": False}


def params(r):
    return dict(model="claude-sonnet-5-5", max_tokens=32000,
                output_config={"effort": "high", "format": {"type": "json_schema", "schema": SCHEMA}},
                messages=[{"role": "user", "content": PROMPT.format(problem=r["problem"][:6000],
                                                                    solution=r["solution"][:12000])}])


def main(args):
    fd = json.load(open(SRC / "final_dataset.json"))
    sol = {f"{r['competition']}___{r['year']}___{r['problem_id']}": r for r in fd}
    corpus = [json.loads(l) for l in open(SRC / "corpus.jsonl")]
    seeds = random.Random(0).sample(corpus, args.n)
    OUT.mkdir(exist_ok=True)
    if not (OUT / "corpus.jsonl").exists():
        (OUT / "corpus.jsonl").symlink_to(SRC / "corpus.jsonl")
    meta = OUT / "meta.jsonl"
    done = {r["seed"] for r in map(json.loads, open(meta))} if meta.exists() else set()
    client, lock, tot = anthropic.Anthropic(max_retries=8), threading.Lock(), [0, 0]

    def one(d):
        r = sol[d["_id"]]
        with client.messages.stream(
            model="claude-sonnet-5-5", max_tokens=32000,
            output_config={"effort": "high", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": PROMPT.format(problem=r["problem"][:6000],
                                                                solution=r["solution"][:12000])}]) as st:
            m = st.get_final_message()
        if m.stop_reason != "end_turn":
            print(d["_id"], m.stop_reason, flush=True)
            return
        out = json.loads(next(b.text for b in m.content if b.type == "text"))
        with lock:
            tot[0] += m.usage.input_tokens
            tot[1] += m.usage.output_tokens
            with open(meta, "a") as f:
                f.write(json.dumps({"seed": d["_id"], **out}) + "\n")

    todo = [d for d in seeds if d["_id"] not in done]
    state = OUT / "batch.json"
    if args.submit:
        reqs = [{"custom_id": f"m{i}", "params": params(sol[d["_id"]])} for i, d in enumerate(todo)]
        b = client.messages.batches.create(requests=reqs)
        json.dump({"batch_id": b.id, "seeds": {f"m{i}": d["_id"] for i, d in enumerate(todo)}}, open(state, "w"))
        print(f"submitted {len(reqs)} as {b.id}")
        return
    if args.collect:
        st = json.load(open(state))
        b = client.messages.batches.retrieve(st["batch_id"])
        if b.processing_status != "ended":
            print(b.processing_status, b.request_counts)
            return
        for r in client.messages.batches.results(st["batch_id"]):
            if r.result.type != "succeeded" or r.result.message.stop_reason != "end_turn":
                continue
            m = r.result.message
            tot[0] += m.usage.input_tokens / 2  # batch price
            tot[1] += m.usage.output_tokens / 2
            out = json.loads(next(x.text for x in m.content if x.type == "text"))
            with open(meta, "a") as f:
                f.write(json.dumps({"seed": st["seeds"][r.custom_id], **out}) + "\n")
    else:
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(one, todo))
    rows = [r for r in map(json.loads, open(meta)) if r.get("ok", True)]
    with open(OUT / "queries.jsonl", "w") as fq, open(OUT / "qrels.tsv", "w") as fr:
        fr.write("query-id\tcorpus-id\tscore\n")
        for i, r in enumerate(rows):
            fq.write(json.dumps({"_id": f"s{i:04d}", "text": TEMPLATE.format(problem=r["new_problem"].strip())}) + "\n")
            fr.write(f"s{i:04d}\t{r['seed']}\t1\n")
    print(f"{len(rows)} synthetic queries; this run {tot[0]:,} in / {tot[1]:,} out "
          f"(~${tot[0] * 2e-6 + tot[1] * 10e-6:.2f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--collect", action="store_true")
    main(ap.parse_args())
