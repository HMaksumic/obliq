"""Implicit-vs-explicit labels for tweets, to mirror how OBLIQ's Twitter gold was built: only tweets
labeled implicit were clustered into themes and became gold (paper App. D.1), and the paper's own
example negative states the stance outright. Labels are per tweet (query-independent) and cached.

    OBLIQ_TASK=twitter_synth2 python tw_implicit.py label     # every positive in qrels_full.tsv
    OBLIQ_TASK=twitter_synth2 python tw_implicit.py qrels     # -> qrels_impl.tsv (implicit positives only)

Index-time feature for the system (Haiku, whole corpus, Message Batches; kept apart from the Opus
evaluation labels above):
    python tw_implicit.py submit
    python tw_implicit.py collect                              # -> taxonomy_twitter/implicit_haiku.jsonl
"""
import argparse
import json
import random
from pathlib import Path

from common import TASK

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / "taxonomy_twitter" / "implicit_labels.jsonl"
DATA = ROOT / "data" / TASK
MODEL = "claude-opus-5-5"
PER_CALL = 25

PROMPT = """You are an expert at analyzing implicit political discourse on Twitter/X. Below are tweets about the 2025-26 military conflict involving Iran, Israel and the United States.

For each tweet, decide whether it communicates its stance IMPLICITLY: through indirection such as sarcasm, irony, hedging, selective framing, euphemism, insinuation or a rhetorical question, so that what the tweet is really saying has to be read between the lines. A tweet is EXPLICIT if it states its position or claim directly (a plain opinion, a direct accusation, an explicit call to action), and also if it is a straightforward news report or factual statement.

TWEETS
{tweets}

Return a label for every tweet, by number."""

SCHEMA = {"type": "object", "properties": {"items": {"type": "array", "items": {
    "type": "object", "properties": {"id": {"type": "integer"}, "implicit": {"type": "boolean"}},
    "required": ["id", "implicit"], "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False}


def labels():
    return {r["_id"]: r["implicit"] for r in map(json.loads, open(LAB))} if LAB.exists() else {}


def positives(name="qrels_full.tsv"):
    pos = {}
    for line in open(DATA / name).read().splitlines()[1:]:
        q, d, s = line.split("\t")
        if int(s) > 0:
            pos.setdefault(q, []).append(d)
    return pos


def label(args):
    import anthropic

    from synth_twitter import calls, corpus, text_of
    text = {d["_id"]: d["text"] for d in corpus()}
    have = labels()
    ids = sorted({d for ds in positives().values() for d in ds} - set(have))
    random.Random(0).shuffle(ids)
    chunks = [ids[i: i + PER_CALL] for i in range(0, len(ids), PER_CALL)]
    client = anthropic.Anthropic(max_retries=8)

    def fn(c):
        body = "\n\n".join(f"[{j + 1}] {' '.join(text[d].split())[:700]}" for j, d in enumerate(c))
        return client.messages.create(
            model=MODEL, max_tokens=8000,
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": PROMPT.format(tweets=body)}])

    n = 0
    with open(LAB, "a") as f:
        for c, m in calls(fn, chunks):
            if m.stop_reason != "end_turn":
                continue
            g = {x["id"]: x["implicit"] for x in text_of(m)["items"]}
            for j, d in enumerate(c):
                if j + 1 in g:
                    f.write(json.dumps({"_id": d, "implicit": g[j + 1]}) + "\n")
                    n += 1
    print(f"labeled {n} of {len(ids)} tweets (Opus prices: x2 the Sonnet estimate above)")


HAIKU = "claude-haiku-4-5"
HOUT = ROOT / "taxonomy_twitter" / "implicit_haiku.jsonl"
HSTATE = ROOT / "taxonomy_twitter" / "implicit_haiku_batch.json"


def corpus_chunks():
    from synth_twitter import corpus
    C = corpus()
    return [C[i: i + PER_CALL] for i in range(0, len(C), PER_CALL)]


def submit(args):
    import anthropic
    reqs = []
    for i, c in enumerate(corpus_chunks()):
        body = "\n\n".join(f"[{j + 1}] {' '.join(d['text'].split())[:700]}" for j, d in enumerate(c))
        reqs.append({"custom_id": f"c{i:05d}", "params": dict(
            model=HAIKU, max_tokens=4000, output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": PROMPT.format(tweets=body)}])})
    b = anthropic.Anthropic().messages.batches.create(requests=reqs)
    json.dump({"batch_id": b.id}, open(HSTATE, "w"))
    print(f"submitted {len(reqs)} requests as {b.id}")


def collect(args):
    import anthropic
    client = anthropic.Anthropic()
    bid = json.load(open(HSTATE))["batch_id"]
    b = client.messages.batches.retrieve(bid)
    if b.processing_status != "ended":
        print(b.processing_status, b.request_counts)
        return
    cs, out, bad, tin, tout = corpus_chunks(), {}, 0, 0, 0
    for r in client.messages.batches.results(bid):
        if r.result.type != "succeeded" or r.result.message.stop_reason != "end_turn":
            bad += 1
            continue
        m = r.result.message
        tin, tout = tin + m.usage.input_tokens, tout + m.usage.output_tokens
        g = {x["id"]: x["implicit"] for x in json.loads(next(x.text for x in m.content if x.type == "text"))["items"]}
        out.update({d["_id"]: g[j + 1] for j, d in enumerate(cs[int(r.custom_id[1:])]) if j + 1 in g})
    with open(HOUT, "w") as f:
        f.writelines(json.dumps({"_id": d, "implicit": v}) + "\n" for d, v in out.items())
    print(f"collected; {len(out)} tweets labeled, {sum(out.values())} implicit; {bad} failed requests; "
          f"~${(tin * 1e-6 + tout * 5e-6) / 2:.2f}")


def qrels(args):
    L, pos = labels(), positives()
    kept = {q: [d for d in ds if L.get(d)] for q, ds in pos.items()}
    kept = {q: ds for q, ds in kept.items() if ds}
    with open(DATA / "qrels_impl.tsv", "w") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        f.writelines(f"{q}\t{d}\t1\n" for q, ds in kept.items() for d in ds)
    n_all, n_imp = sum(map(len, pos.values())), sum(map(len, kept.values()))
    unl = sum(d not in L for ds in pos.values() for d in ds)
    print(f"{n_imp}/{n_all} positives implicit ({unl} unlabeled); {len(kept)}/{len(pos)} queries keep >=1")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["label", "qrels", "submit", "collect"])
    a = ap.parse_args()
    {"label": label, "qrels": qrels, "submit": submit, "collect": collect}[a.cmd](a)
