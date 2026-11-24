"""Sonnet as a pointwise judge on the same held-out pairs the Qwen judges were scored on (OpenRouter).

Same system prompt and question as the Qwen judge (qwen_rerank.render_parts, "implicit" variant), plus
a request for JSON {"answer": "Yes"|"No", "confidence": 0-100}. Anthropic models return no token
logprobs, so p(yes) = confidence/100 for a Yes and 1 - confidence/100 for a No. No extended thinking,
to keep the call comparable with a single-token judge and cheap. The real cost of every call is logged
and the run stops if total spend passes --max-usd.

    python judge_sonnet.py --pairs scores_base8b_pilot400.jsonl --tag sonnet_pilot400
"""
import argparse
import json
import os
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import judge_tinker as jt
from qwen_rerank import render_parts

URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "anthropic/claude-sonnet-5.5"
MAX_TOKENS = 400  # hard cases get a short explanation before the JSON; 50 truncated them
ASK = ('\n\nReply with JSON only, no other text: {"answer": "Yes" or "No", "confidence": an integer 0-100 '
       'for how sure you are of that answer}.')


def call(system, user, key):
    body = {"model": MODEL, "max_tokens": MAX_TOKENS, "temperature": 0, "usage": {"include": True},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except Exception as e:  # rate limits and transient errors
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))


def main(a):
    key = os.environ["OPENROUTER_API_KEY"]
    want = [json.loads(l) for l in open(jt.J / a.pairs)]
    pairs = {(r["qid"], r["doc_id"]): r for r in map(json.loads, open(jt.J / "pairs_eval.jsonl"))}
    rows = [pairs[(w["qid"], w["doc_id"])] for w in want]
    spent, lock, stop = [0.0], threading.Lock(), threading.Event()
    log = open(jt.J / f"raw_{a.tag}.jsonl", "w")

    def one(r):
        if stop.is_set():
            return None
        system, head, tmpl = render_parts(r["query"], "implicit")
        out = call(system, head + tmpl.format(text=r["doc"], extra="") + ASK, key)
        text = out["choices"][0]["message"]["content"] or ""
        cost = float(out.get("usage", {}).get("cost", 0) or 0)
        m = list(re.finditer(r'"answer"\s*:\s*"(yes|no)".*?"confidence"\s*:\s*(\d+)', text, re.I | re.S))
        m = m[-1] if m else None
        p = None
        if m:
            c = min(100, int(m.group(2))) / 100
            p = c if m.group(1).lower() == "yes" else 1 - c
        with lock:
            spent[0] += cost
            log.write(json.dumps({"qid": r["qid"], "doc_id": r["doc_id"], "reply": text, "cost": cost}) + "\n")
            if spent[0] > a.max_usd:
                stop.set()
        return p

    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        ps = list(ex.map(one, rows))
    ok = [(r, p) for r, p in zip(rows, ps) if p is not None]
    print(f"{len(ok)}/{len(rows)} parsed, ${spent[0]:.3f} spent, {time.time() - t0:.0f}s"
          + ("  [STOPPED at spend cap]" if stop.is_set() else ""))
    with open(jt.J / f"scores_{a.tag}.jsonl", "w") as f:
        for r, p in ok:
            f.write(json.dumps({"qid": r["qid"], "doc_id": r["doc_id"], "kind": r["kind"], "label": r["label"],
                                "p_yes": p}) + "\n")
    jt.report(a.tag, [r for r, _ in ok], [p for _, p in ok], model=MODEL, usd=round(spent[0], 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="scores_base8b_pilot400.jsonl", help="which pairs (qid, doc_id) to judge")
    ap.add_argument("--tag", default="sonnet_pilot400")
    ap.add_argument("--max-usd", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=8)
    main(ap.parse_args())
