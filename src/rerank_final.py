"""Part D: a final listwise LLM rerank of what the feedback loop found (synthetic Writing-Style only).

Input: a judge_ladder.py run's saved rankings (runs/writing_synth2/judges/<tag>_<split>_rankings.json), one arm
(default robust). The loop's final top K goes to one listwise call with writing_big.ALIGNED, the frozen run-1
prompt (judge authorship by style, ignore topic). Candidates are shuffled with a per-query seed, as in run 1, so
the reranker cannot copy the loop's order. One call per query yields two systems, with no extra cost:

  free       the top K in the reranker's order, then the rest of the loop's ranking
  verdicts   the loop's "yes" documents stay first and the reranker orders inside that block and inside the
             rest of the top K (the loop's verdicts are kept, the reranker only reorders within each group)

Reported against the loop's own ranking: nDCG@10 with paired 95% bootstrap CIs over queries, R@100, and USD.

    python rerank_final.py --run sonnet55 --model anthropic/claude-sonnet-5.5:medium --k 30 --max-usd 6
    python rerank_final.py --run sonnet55 --model anthropic/claude-sonnet-5.5:medium --k 30 --report
"""
import argparse
import json
import os
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["OBLIQ_TASK"] = "writing_synth2"  # synthetic only, by construction
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import judges  # noqa: E402
import qac_live as L  # noqa: E402
from common import ROOT, runs_dir  # noqa: E402
from writing_big import ALIGNED, RANK_SCHEMA  # noqa: E402

CACHE = runs_dir() / "judges"
OUT = ROOT / "results" / "judges"


def call(model, effort, prompt, price):
    import requests
    body = {"model": model, "max_tokens": 16000, "usage": {"include": True},
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "ranking", "strict": True,
                                                                       "schema": RANK_SCHEMA}}}
    if effort:
        body["reasoning"] = {"effort": effort}
    r = requests.post(f"{judges.PRIME_URL}/chat/completions", json=body, timeout=900,
                      headers={"Authorization": f"Bearer {os.environ['PRIME_API_KEY']}"})
    d = r.json()
    if r.status_code != 200 or "choices" not in d:
        raise RuntimeError(f"HTTP {r.status_code}: {str(d)[:300]}")
    ch, u = d["choices"][0], d.get("usage") or {}
    if ch.get("finish_reason") not in ("stop", "end_turn"):
        raise RuntimeError(f"incomplete reply: {ch.get('finish_reason')}")
    m = re.search(r"\{.*\}", ch["message"]["content"] or "", re.S)
    order = json.loads(m.group(0))["ranking"]
    pt, ct = u.get("prompt_tokens") or 0, u.get("completion_tokens") or 0
    return order, float(u.get("cost") or 0.0) or pt * price[0] + ct * price[1]


def boot(diff, n=2000, seed=0):
    d = np.asarray(diff)
    rng = np.random.default_rng(seed)
    b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main(a):
    ids, X, Qe, tune, ev, text, qtext = L.data()
    items = {"tune": tune, "eval": ev}[a.split]
    R = json.load(open(CACHE / f"{a.run}_{a.split}_rankings.json"))["per_query"]
    model, _, effort = a.model.partition(":")
    tag = f"{a.run}_{a.arm}_{model.split('/')[-1]}{'-' + effort if effort else ''}_k{a.k}_{a.split}"
    path = CACHE / f"rerank_{tag}.jsonl"
    done = {r["qid"]: r for r in map(json.loads, open(path))} if path.exists() else {}
    spent = sum(r["usd"] for r in done.values())
    price = judges.prime_prices()[model]
    lock = threading.Lock()

    def one(it):
        nonlocal spent
        q = it["qid"]
        with lock:
            if q in done or spent >= a.max_usd:
                return
        base = R[q][a.arm]["ranking"]
        c = random.Random(q).sample(base[: a.k], min(a.k, len(base)))
        body = "\n\n".join(f"[{j + 1}] {text[d][:3000]}" for j, d in enumerate(c))
        order, usd = call(model, effort or None, ALIGNED.format(k=len(c), query=qtext[it["qi"]][:3000], cands=body), price)
        ranked = list(dict.fromkeys(c[j - 1] for j in order if isinstance(j, int) and 1 <= j <= len(c)))
        ranked += [d for d in c if d not in set(ranked)]  # anything it dropped keeps its shuffled place, at the end
        row = {"qid": q, "order": ranked, "usd": usd}
        with lock:
            done[q] = row
            spent += usd
            with open(path, "a") as f:
                f.write(json.dumps(row) + "\n")

    if not a.report:
        with ThreadPoolExecutor(a.workers) as ex:
            errs = [e for e in ex.map(lambda it: _safe(one, it), items) if e]
        print(f"== {len(done)}/{len(items)} reranked, ${spent:.2f}; {len(errs)} errors {errs[:2]}", flush=True)

    rows = {"loop": [], "free": [], "verdicts": []}
    rec = {"loop": [], "free": [], "verdicts": []}
    have = [it for it in items if it["qid"] in done]
    for it in have:
        q, arm = it["qid"], R[it["qid"]][a.arm]
        base, order = arm["ranking"], done[q]["order"]
        yes = {d for d, y in zip(arm["asked"], arm["verdicts"]) if y}
        free = order + [d for d in base if d not in set(order)]
        top = set(base[: a.k])
        verd = [d for d in order if d in yes] + [d for d in order if d not in yes]
        verd = verd + [d for d in base if d not in top]
        for name, r in (("loop", base), ("free", free), ("verdicts", verd)):
            rows[name].append(L.ndcg(r, it["rel"]))
            rec[name].append(L.recall(r, it["rel"], 100))
    out = {"run": a.run, "arm": a.arm, "reranker": a.model, "k": a.k, "split": a.split, "n": len(have),
           "usd": round(sum(done[it["qid"]]["usd"] for it in have), 4), "systems": {}}
    print(f"== {a.arm} arm of judge run {a.run}, then {a.model} listwise over its top {a.k}; {len(have)} queries, "
          f"${out['usd']:.2f}")
    for name in rows:
        d = boot(np.array(rows[name]) - np.array(rows["loop"])) if name != "loop" else None
        out["systems"][name] = {"ndcg10": float(np.mean(rows[name])), "r100": float(np.mean(rec[name])),
                                "minus_loop": d}
        print(f"   {name:9s} nDCG@10 {np.mean(rows[name]):.3f}  R@100 {np.mean(rec[name]):.3f}"
              + (f"   vs loop {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]" if d else ""))
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / f"rerank_{tag}.json", "w"), indent=1)


def _safe(f, it):
    try:
        f(it)
    except Exception as e:  # one failed query must not lose the others; rerun resumes
        return f"{it['qid']}: {e!r}"[:300]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="judge_ladder.py tag whose rankings to rerank")
    ap.add_argument("--arm", default="robust", choices=["cascade", "loop", "robust"])
    ap.add_argument("--model", required=True, help="Prime model id[:effort]")
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--split", default="eval", choices=["tune", "eval"])
    ap.add_argument("--max-usd", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--report", action="store_true", help="score what is cached, no calls")
    main(ap.parse_args())
