"""Representation sufficiency S: how much of the relevance signal survives when a judge sees only the
index-time attribute representations instead of the full texts. Synthetic sets only.

For each task: 50 queries x (1 positive + 1 hard negative = the top dense-ranked non-positive) = 100
pairs. A Sonnet judge grades each pair 0-3 under the task's relevance definition, once on the full
texts and once on the representations. S = AUC(representations) / AUC(full texts).

    python extractability.py describe-writing   # Haiku style descriptions for the sampled Writing docs
    python extractability.py run
"""
import json
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "extractability"
N_Q = 50
JUDGE = "claude-sonnet-5-5"

TASKS = {
    "math_synth": "Two math problems match when their solutions turn on the same key insight or plan of attack, "
                  "even if they come from different areas and look nothing alike.",
    "twitter_synth2": "A tweet matches the search request when it takes the described stance IMPLICITLY (sarcasm, "
                      "irony, insinuation, framing, a rhetorical question); tweets stating it outright, or news "
                      "reports, do not match.",
    "writing_synth2": "Two passages match when they were written by the same author, judged by writing style "
                     "(voice, rhythm, word choice, punctuation habits), ignoring topic.",
    "congress_synth2": "B matches A when B contains the congressional-hearing exchange that the post A is trying to "
                      "recall. The post is a hazy memory: it leaves out names, dates and committees and deliberately "
                      "gets one or two details wrong, so match on the exchange's dynamic, emotional register and "
                      "rhetorical moves, not on exact details.",
}
REPR = {"math_synth": "solution sketches written by a model", "twitter_synth2": "a model-written summary of the "
        "tweet's stance (the request itself is already a description)", "writing_synth2": "model-written "
        "descriptions of each passage's writing style", "congress_synth2": "the post (A) and a model-written "
        "description of the exchange in the passage (B)"}

STYLE_PROMPT = """Describe the writing style of the passage below so that another passage by the same author, on a completely different topic, could be recognized from your description. Cover voice and persona, sentence length and rhythm, punctuation and formatting habits, vocabulary and register, and any recurring tics. Do not mention the topic or the content. 60 to 100 words.

PASSAGE
{text}"""

JUDGE_PROMPT = """{definition}

{what}

A
{a}

B
{b}

Grade how well B matches A under the definition above: 3 = clearly matches, 2 = probably, 1 = probably not, 0 = clearly not."""
GRADE_SCHEMA = {"type": "object", "properties": {"grade": {"type": "integer", "enum": [0, 1, 2, 3]}},
                "required": ["grade"], "additionalProperties": False}


def load_task(task):
    os.environ["OBLIQ_TASK"] = task
    import importlib

    import common
    importlib.reload(common)
    corpus, queries, ex = common.load()
    qname = "qrels_impl.tsv" if task == "twitter_synth2" else "qrels.tsv"
    return corpus, queries, ex, common.load_qrels(qname), common


def pairs(task):
    corpus, queries, ex, qrels, common = load_task(task)
    ids = [d["_id"] for d in corpus]
    dense = np.load(ROOT / "runs" / task / "qwen3-0.6b_scores.npy")
    qi = {q["_id"]: i for i, q in enumerate(queries)}
    allpos = qrels
    if task == "twitter_synth2":
        full = common.load_qrels("qrels_full.tsv")
        allpos = {q: set(r) | set(full.get(q, {})) for q, r in qrels.items()}
    rng = random.Random(0)
    out = []
    for q in rng.sample(sorted(qrels), N_Q):
        run = common.rank(dense[qi[q]], ids, ex.get(q, []), k=200)
        neg = next(d for d in run if d not in allpos[q])
        out += [(q, rng.choice(sorted(qrels[q])), 1), (q, neg, 0)]
    return out


def representations(task):
    """(query representation, doc representation) lookups."""
    if task == "math_synth":
        sk = {r["_id"]: r["sketch"] for f in ("sketches.jsonl", "query_sketches_math_synth.jsonl")
              for r in map(json.loads, open(ROOT / "sketches" / f))}
        return sk.get, sk.get
    if task == "twitter_synth2":
        g = {r["_id"]: r["gloss"] for r in map(json.loads, open(ROOT / "taxonomy_twitter" / "glosses.jsonl"))}
        return (lambda q: None), g.get
    if task == "congress_synth2":
        f = ROOT / "congress_big" / "desc" / "sample_qwen.jsonl" if os.environ.get("REPR") == "qwen" \
            else OUT / "congress_scenarios.jsonl"
        sc = {r["_id"]: r["scenario"] for r in map(json.loads, open(f))}
        return (lambda q: None), sc.get
    st = {r["_id"]: r["style"] for r in map(json.loads, open(OUT / "writing_styles.jsonl"))}
    return st.get, st.get


def calls(fn, items, workers=8):
    lock, tot, res = threading.Lock(), [0, 0], []

    def wrap(x):
        m = fn(x)
        with lock:
            tot[0] += m.usage.input_tokens
            tot[1] += m.usage.output_tokens
        return x, m

    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(wrap, items))
    return res, tot


def describe_writing():
    import anthropic
    corpus, queries, *_ = load_task("writing_synth2")
    text = {d["_id"]: d["text"] for d in corpus} | {q["_id"]: q["text"] for q in queries}
    need = sorted({x for q, d, _ in pairs("writing_synth2") for x in (q, d)})
    client = anthropic.Anthropic(max_retries=8)
    fn = lambda i: client.messages.create(model="claude-haiku-4-5", max_tokens=1000,
                                          messages=[{"role": "user", "content": STYLE_PROMPT.format(text=text[i])}])
    res, tot = calls(fn, need)
    OUT.mkdir(exist_ok=True)
    with open(OUT / "writing_styles.jsonl", "w") as f:
        for i, m in res:
            f.write(json.dumps({"_id": i, "style": next(b.text for b in m.content if b.type == "text").strip()}) + "\n")
    print(f"{len(need)} style descriptions; ~${tot[0] * 1e-6 + tot[1] * 5e-6:.2f}")


SCENARIO_PROMPT = """Below is a passage from a US congressional hearing transcript. Describe the exchange in it the way someone who watched it might remember it: who is pressing whom (by role, never by name), the dynamic between them, the emotional register, the rhetorical moves (a trap, a deflection, a gotcha document, stonewalling, an admission), and anything memorable that happens. Do not use names, dates, committees or quotes. 60 to 100 words.

PASSAGE
{text}"""


def describe_congress():
    import anthropic
    corpus, queries, *_ = load_task("congress_synth2")
    text = {d["_id"]: d["text"] for d in corpus}
    need = sorted({d for q, d, _ in pairs("congress_synth2")})
    client = anthropic.Anthropic(max_retries=8)
    fn = lambda i: client.messages.create(model="claude-haiku-4-5", max_tokens=1000, messages=[
        {"role": "user", "content": SCENARIO_PROMPT.format(text=text[i][:6000])}])
    res, tot = calls(fn, need)
    OUT.mkdir(exist_ok=True)
    with open(OUT / "congress_scenarios.jsonl", "w") as f:
        for i, m in res:
            f.write(json.dumps({"_id": i, "scenario": next(b.text for b in m.content if b.type == "text").strip()}) + "\n")
    print(f"{len(need)} scenario descriptions; ~${tot[0] * 1e-6 + tot[1] * 5e-6:.2f}")


def auc(scores, labels):
    s, y = np.array(scores, float), np.array(labels)
    pos, neg = s[y == 1], s[y == 0]
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def run():
    import anthropic
    client = anthropic.Anthropic(max_retries=8)
    OUT.mkdir(exist_ok=True)
    results = {}
    only = sys.argv[2:]
    for task, definition in TASKS.items():
        if only and task not in only:
            continue
        corpus, queries, *_ = load_task(task)
        text = {d["_id"]: d["text"] for d in corpus} | {q["_id"]: q["text"] for q in queries}
        if task == "math_synth":
            from common import query_problem
            text |= {q["_id"]: query_problem(q["text"]) for q in queries}
        P = pairs(task)
        rq, rd = representations(task)
        jobs = []
        for q, d, y in P:
            jobs.append(("full", q, d, y, text[q][:4000], text[d][:4000], "Full texts:"))
            jobs.append(("repr", q, d, y, (rq(q) or text[q])[:4000], rd(d), f"You see only {REPR[task]}, not the texts."))
        fn = lambda j: client.messages.create(
            model=JUDGE, max_tokens=4000,
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": GRADE_SCHEMA}},
            messages=[{"role": "user", "content": JUDGE_PROMPT.format(definition=definition, what=j[6], a=j[4], b=j[5])}])
        res, tot = calls(fn, jobs)
        g = {"full": ([], []), "repr": ([], [])}
        raw = open(OUT / f"grades_{task}{'_' + os.environ['REPR'] if os.environ.get('REPR') else ''}.jsonl", "w")
        for j, m in res:
            t = next((b.text for b in m.content if b.type == "text"), "").strip()
            try:
                grade = json.loads(t)["grade"]
            except (ValueError, KeyError):
                grade = None
            raw.write(json.dumps({"cond": j[0], "q": j[1], "d": j[2], "y": j[3], "reply": t[:80], "stop": m.stop_reason}) + "\n")
            if grade is not None:
                g[j[0]][0].append(grade)
                g[j[0]][1].append(j[3])
        a_full, a_repr = auc(*g["full"]), auc(*g["repr"])
        print(f"  parsed {len(g['full'][0])}/{len(P)} full and {len(g['repr'][0])}/{len(P)} repr grades", flush=True)
        results[task] = {"auc_full": a_full, "auc_repr": a_repr, "S": a_repr / a_full,
                         "cost": tot[0] * 2e-6 + tot[1] * 10e-6}
        print(f"{task:16s} AUC full {a_full:.3f}  AUC repr {a_repr:.3f}  S = {a_repr / a_full:.3f}  "
              f"(~${results[task]['cost']:.2f})", flush=True)
    name = "results.json" if not only else f"results_{'_'.join(only)}{'_' + os.environ['REPR'] if os.environ.get('REPR') else ''}.json"
    json.dump(results, open(OUT / name, "w"), indent=1)


if __name__ == "__main__":
    {"describe-writing": describe_writing, "describe-congress": describe_congress, "run": run}[sys.argv[1]]()
