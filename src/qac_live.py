"""Query-as-classifier with a real verifier: Sonnet 5.5 (via OpenRouter) judges "same author?" yes/no.
Writing-Style synthetic set only (writing_synth2). Gold labels are read only to score results afterwards
and to measure the verifier's error rates on the tune split; the methods never see them.

Same split, representation and methods as qac_sim.py (LUAR-MUD, seed-0 tune/eval halves). Budget 50 per
query in 2 rounds of 25, matching the repo's frozen system (one listwise Sonnet call on the top 50).
Within a query, a document is judged once and the verdict is shared by every arm that asks for it.

    OBLIQ_TASK=writing_synth2 python qac_live.py pilot --n 20   # tune split: verifier error rates and cost
    OBLIQ_TASK=writing_synth2 python qac_live.py select         # simulate on tune at those rates -> FROZEN
    OBLIQ_TASK=writing_synth2 python qac_live.py run            # eval split, once: cascade vs frozen loop

Real queries (test-only), once, with the frozen config; resumable, checkpointed after every chunk:
    OBLIQ_TASK=writing python qac_live.py final --final --max-usd 20
"""
import argparse
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from types import SimpleNamespace

import numpy as np
import requests

import qac_sim as S
from common import TASK, load, load_qrels, ndcg, recall

assert TASK in ("writing_synth2", "writing"), f"{TASK}: Writing-Style only"
ROOT = S.ROOT
RUNS = ROOT / "runs" / TASK
FROZEN = ROOT / "results" / "qac_live_writing_FROZEN.md"
MODEL, EFFORT = "anthropic/claude-sonnet-5.5", "medium"  # effort as in writing_big.py's rerank
URL = "https://openrouter.ai/api/v1/chat/completions"
ROUNDS = 2  # budget 50 = 2 x S.B
ORDER_SEED = 0  # real queries are processed in this fixed random order, so any prefix is a random sample

# The first two paragraphs are writing_big.ALIGNED verbatim; only the task changes (yes/no instead of a ranking).
PROMPT = """You are an expert in authorship analysis and stylometry. Below are a QUERY passage and {k} CANDIDATE passages. For each candidate, decide whether it was written by the same author as the query.

Judge writing style, not topic: sentence rhythm and syntactic patterns, hedging and epistemic stance, characteristic vocabulary and phrasing, punctuation and formatting habits, tone and rhetorical posture. The same author writes about many different topics, so a candidate on the same topic as the query is NOT more likely to be by the same author for that reason.

Any number of the candidates, including none or all, may be by the query's author.

QUERY
{query}

CANDIDATES
{cands}

Return a verdict for every candidate, by number."""

SCHEMA = {"type": "object", "properties": {"items": {"type": "array", "items": {
    "type": "object", "properties": {"id": {"type": "integer"}, "same_author": {"type": "boolean"}},
    "required": ["id", "same_author"], "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False}


def norm(t):
    return " ".join(t.split())[:3000]  # as writing_big.py


class BudgetExceeded(Exception):
    pass


class Sonnet:
    """The live verifier. Verdicts are cached per (query, doc) in a JSONL file, so a rerun never pays twice."""

    def __init__(self, path, max_usd):
        self.path, self.max_usd, self.lock = path, max_usd, threading.Lock()
        self.v, self.cost, self.calls, self.wasted, self.qc = {}, 0.0, 0, 0.0, {}
        if path.exists():
            for r in map(json.loads, open(path)):
                self.v.update({(r["qid"], d): y for d, y in zip(r["docs"], r["verdicts"])})
                self.cost += r["cost"]
                self.calls += 1
                self.qc[r["qid"]] = self.qc.get(r["qid"], 0.0) + r["cost"]
        self.cost_before = self.cost
        self.key = os.environ["OPENROUTER_API_KEY"]

    def judge(self, qid, query, docs, text):
        with self.lock:
            new = [d for d in docs if (qid, d) not in self.v]
        if new:
            self.call(qid, query, new, text)
        with self.lock:
            return [self.v[(qid, d)] for d in docs]

    def call(self, qid, query, new, text):
        c = sorted(new)
        random.Random(qid + "|" + ",".join(c)).shuffle(c)  # candidate order carries no first-stage rank
        prompt = PROMPT.format(k=len(c), query=query, cands="\n\n".join(f"[{j + 1}] {text[d]}" for j, d in enumerate(c)))
        body = {"model": MODEL, "max_tokens": 16000, "reasoning": {"effort": EFFORT}, "usage": {"include": True},
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "verdicts", "strict": True, "schema": SCHEMA}},
                "messages": [{"role": "user", "content": prompt}]}
        err = None
        for attempt in range(6):
            with self.lock:
                if self.cost >= self.max_usd:
                    raise BudgetExceeded(f"spent ${self.cost:.2f} >= cap ${self.max_usd:.2f}")
            try:
                r = requests.post(URL, json=body, timeout=600, headers={"Authorization": f"Bearer {self.key}"})
                d = r.json()
                if r.status_code != 200 or "choices" not in d:
                    raise RuntimeError(f"HTTP {r.status_code}: {str(d)[:300]}")
                u = d.get("usage") or {}
                cost = float(u.get("cost") or 0.0)
                with self.lock:
                    self.cost += cost
                ch = d["choices"][0]
                if ch.get("finish_reason") != "stop":
                    with self.lock:
                        self.wasted += cost
                    raise RuntimeError(f"finish_reason {ch.get('finish_reason')}")
                items = json.loads(ch["message"]["content"])["items"]
                got = [x["id"] for x in items]
                if sorted(got) != list(range(1, len(c) + 1)):
                    with self.lock:
                        self.wasted += cost
                    raise RuntimeError(f"ids {sorted(got)} for {len(c)} candidates")
                ys = {x["id"]: int(bool(x["same_author"])) for x in items}
                rec = {"qid": qid, "docs": c, "verdicts": [ys[j + 1] for j in range(len(c))], "cost": cost,
                       "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                       "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                       "provider": d.get("provider")}
                with self.lock:
                    self.v.update({(qid, dd): y for dd, y in zip(c, rec["verdicts"])})
                    self.calls += 1
                    self.qc[qid] = self.qc.get(qid, 0.0) + cost
                    with open(self.path, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                return
            except BudgetExceeded:
                raise
            except Exception as e:  # network, HTTP, truncation, malformed JSON: retry with backoff
                err = e
                time.sleep(min(60, 5 * 2 ** attempt))
        raise RuntimeError(f"{qid}: verifier failed 6 times; last error: {err}")


class Oracle:
    """One arm's view of the live verifier, with qac_sim.Oracle's invariants: no re-asks, no banned docs, budget."""

    def __init__(self, pub, ids, sonnet, query, text, budget):
        self.pub, self.ids, self.sonnet, self.query, self.text = pub, ids, sonnet, query, text
        self.ban, self.budget, self.used, self.asked, self.order = set(pub["ban"].tolist()), budget, 0, set(), []

    def __call__(self, docs):
        docs = [int(d) for d in docs]
        assert len(set(docs)) == len(docs) and not set(docs) & self.asked and not set(docs) & self.ban
        self.used += len(docs)
        assert self.used <= self.budget
        self.asked |= set(docs)
        self.order += docs
        return self.sonnet.judge(self.pub["qid"], self.query, [self.ids[d] for d in docs], self.text)


def process(it, arms, ids, X, Qe, sonnet, query, text):
    pub = {k: it[k] for k in ("qid", "qi", "ban")}  # what the methods may see: no gold
    out = {}
    for name, (m, hp) in arms.items():
        run, orc = S.Run(m, hp, pub, X, Qe, True), Oracle(pub, ids, sonnet, query, text, S.B * ROUNDS)
        rankings = []
        for t in range(ROUNDS):
            docs = run.pick(t)
            run.observe(docs, orc(docs))
            rankings.append(run.ranking(ids))
        out[name] = {"asked": [ids[d] for d in orc.order], "verdicts": [run.lab[d] for d in orc.order],
                     "rankings": rankings}
    return out


def scored(it, arm):
    """[(nDCG@10, R@100, found) after each round], scored against gold after the fact."""
    rel, gold = it["rel"], set(it["rel"])
    return [(ndcg(r, rel), recall(r, rel, 100), len(set(arm["asked"][: S.B * (t + 1)]) & gold) / len(gold))
            for t, r in enumerate(arm["rankings"])]


def confusion(rows):
    """rows: (verdict, is_gold) pairs -> miss rate, false-alarm rate, precision, counts."""
    tp = sum(1 for y, g in rows if y and g)
    fn = sum(1 for y, g in rows if not y and g)
    fp = sum(1 for y, g in rows if y and not g)
    tn = sum(1 for y, g in rows if not y and not g)
    return {"miss": fn / max(1, tp + fn), "false_alarm": fp / max(1, fp + tn), "precision": tp / max(1, tp + fp),
            "tp": tp, "fn": fn, "fp": fp, "tn": tn}


def data():
    ids, X, Qe, tune, ev = S.setup(SimpleNamespace(rep="luar", qrels="qrels.tsv"))
    corpus, queries, _ = load()
    text = {d["_id"]: norm(d["text"]) for d in corpus}
    qtext = [norm(q["text"]) for q in queries]
    return ids, X, Qe, tune, ev, text, qtext


def execute(items, arms, ids, X, Qe, sonnet, text, qtext, workers):
    for _, hp in arms.values():
        S.transform(X, Qe, hp.get("alpha"))  # fill qac_sim's cache before threads share it
    res, failed = {}, {}
    with ThreadPoolExecutor(workers) as ex:
        fut = {ex.submit(process, it, arms, ids, X, Qe, sonnet, qtext[it["qi"]], text): it["qid"] for it in items}
        for i, f in enumerate(as_completed(fut), 1):
            try:
                res[fut[f]] = f.result()
            except Exception as e:
                failed[fut[f]] = repr(e)
            if i % 10 == 0 or i == len(items):
                print(f"   {i}/{len(items)} queries, ${sonnet.cost - sonnet.cost_before:.2f} spent this run", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} queries failed (verdicts so far are cached; rerun resumes): "
                         f"{dict(list(failed.items())[:3])}")
    return res


def pilot(a):
    ids, X, Qe, tune, ev, text, qtext = data()
    items = tune[: a.n]
    sonnet = Sonnet(RUNS / "qac_live_tune.jsonl", a.max_usd)
    print(f"== Pilot: today's cascade (LUAR top 50, 2 calls of 25) with Sonnet as verifier; first {len(items)} "
          f"tune queries; model {MODEL}, effort {EFFORT}")
    res = execute(items, {"cascade": ("cascade", {"alpha": None})}, ids, X, Qe, sonnet, text, qtext, a.workers)
    rows = [(y, d in it["rel"]) for it in items for d, y in zip(res[it["qid"]]["cascade"]["asked"],
                                                             res[it["qid"]]["cascade"]["verdicts"])]
    c = confusion(rows)
    sc = {it["qid"]: scored(it, res[it["qid"]]["cascade"]) for it in items}
    fs = S.exp0(items, ids, X, Qe, [None])[None]
    recs = [json.loads(l) for l in open(sonnet.path)]
    recs = [r for r in recs if r["qid"] in {it["qid"] for it in items}]
    print(f"   verifier on {len(rows)} judgments: misses {c['miss']:.1%} of gold ({c['fn']}/{c['tp'] + c['fn']}), "
          f"false alarms on {c['false_alarm']:.1%} of non-gold ({c['fp']}/{c['fp'] + c['tn']}), precision {c['precision']:.1%}")
    print(f"   nDCG@10: first stage {fs[0]:.3f}; cascade @25 {S.mean_at(sc, 1):.3f}, @50 {S.mean_at(sc, 2):.3f}")
    n_tok = np.mean([r["prompt_tokens"] for r in recs])
    print(f"   cost: ${sum(r['cost'] for r in recs) / len(items):.4f}/query for 50 judged docs "
          f"(mean {n_tok:.0f} prompt / {np.mean([r['completion_tokens'] for r in recs]):.0f} completion tokens per call, "
          f"{np.mean([r['reasoning_tokens'] or 0 for r in recs]):.0f} of them reasoning); "
          f"${sonnet.wasted:.3f} on retried calls; providers {sorted({str(r['provider']) for r in recs})}")


def measured_noise(tune):
    path = RUNS / "qac_live_tune.jsonl"
    gold = {it["qid"]: it["rel"] for it in tune}
    rows = [(y, d in gold[r["qid"]]) for r in map(json.loads, open(path)) for d, y in zip(r["docs"], r["verdicts"])]
    return confusion(rows)


def select(a):
    if (RUNS / "qac_live_eval.jsonl").exists():
        raise SystemExit("the eval split has already been run against the frozen config; not re-selecting")
    ids, X, Qe, tune, ev, *_ = data()
    c = measured_noise(tune)
    fn, fp = c["miss"], c["false_alarm"]
    print(f"== Select (tune split, simulation, budget {S.B * ROUNDS}) at the pilot's measured verifier error rates: "
          f"miss {fn:.3f}, false alarm {fp:.4f}")
    e0 = S.exp0(tune, ids, X, Qe, S.ALPHAS)
    best_alpha = max(S.ALPHAS, key=lambda al: (e0[al][0], al is None))  # same rule as qac_sim.py
    base = S.simulate("cascade", {"alpha": None}, tune, ids, X, Qe, True, fn, fp)
    print(f"   cascade (today) {S.mean_at(base, ROUNDS):.3f}")
    best = None
    for m in ("rocchio", "nearest", "logistic"):
        for hp in S.grid(m, best_alpha):
            sc = S.mean_at(S.simulate(m, hp, tune, ids, X, Qe, True, fn, fp), ROUNDS)
            print(f"   {m:9s} {json.dumps(hp):55s} {sc:.3f}", flush=True)
            if best is None or sc > best[0] + 1e-12:
                best = (sc, m, hp)
    sc, m, hp = best
    cfg = {"method": m, "hp": hp, "budget": S.B * ROUNDS, "batch": S.B, "model": MODEL, "effort": EFFORT,
           "verifier_miss_tune": round(fn, 4), "verifier_false_alarm_tune": round(fp, 4)}
    FROZEN.write_text(
        f"# Frozen: query-as-classifier loop with a live Sonnet verifier, Writing-Style\n\n"
        f"Recorded {date.today()} by `qac_live.py select`, before the eval split is run.\n\n"
        f"- Chosen on the tune split in simulation at the verifier error rates measured in the pilot "
        f"(tune queries only). Simulated tune nDCG@10 at budget {S.B * ROUNDS}: {sc:.3f}, vs {S.mean_at(base, ROUNDS):.3f} "
        f"for today's cascade.\n"
        f"- Evaluation: the {len(ev)} eval-split queries of writing_synth2, run once with `qac_live.py run`; "
        f"primary comparison is the loop vs today's cascade (LUAR top 50) with the same verifier, nDCG@10 at budget "
        f"{S.B * ROUNDS}, paired bootstrap.\n"
        f"- Prompt: `qac_live.PROMPT` (writing_big.ALIGNED's criteria, yes/no per candidate).\n\n"
        f"config: {json.dumps(cfg)}\n")
    print(f"\n   frozen: {json.dumps(cfg)}\n   -> {FROZEN.relative_to(ROOT)}")


def run(a):
    cfg = json.loads(re.search(r"^config: (.*)$", FROZEN.read_text(), re.M).group(1))
    ids, X, Qe, tune, ev, text, qtext = data()
    assert cfg["budget"] == S.B * ROUNDS and cfg["model"] == MODEL and cfg["effort"] == EFFORT
    arms = {"cascade": ("cascade", {"alpha": None}), "loop": (cfg["method"], cfg["hp"])}
    sonnet = Sonnet(RUNS / "qac_live_eval.jsonl", a.max_usd)
    print(f"== Eval split ({len(ev)} queries), live Sonnet verifier; frozen {json.dumps(cfg)}")
    res = execute(ev, arms, ids, X, Qe, sonnet, text, qtext, a.workers)
    sc = {name: {it["qid"]: scored(it, res[it["qid"]][name]) for it in ev} for name in arms}
    fs = S.exp0(ev, ids, X, Qe, [None])[None]
    print(f"\n   {'':34s} nDCG@10/found @25    nDCG@10/found @50   R@100")
    print(f"   {'first stage (LUAR, no verifier)':34s} {fs[0]:.3f}{'':37s}{fs[1]:.3f}")
    for name, (m, hp) in arms.items():
        s = sc[name]
        print(f"   {name + ' (' + m + ')':34s} {S.mean_at(s, 1):.3f} / {S.mean_at(s, 1, 2):.3f}        "
              f"{S.mean_at(s, 2):.3f} / {S.mean_at(s, 2, 2):.3f}       {S.mean_at(s, 2, 1):.3f}")
    d, lo, hi, w, l = S.boot(sc["loop"], sc["cascade"], ROUNDS)
    print(f"\n   loop - cascade at budget {S.B * ROUNDS}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}] (paired bootstrap, 10k), "
          f"better on {w}, worse on {l}")
    for name in arms:
        rows = [(y, dd in it["rel"]) for it in ev for dd, y in zip(res[it["qid"]][name]["asked"], res[it["qid"]][name]["verdicts"])]
        c = confusion(rows)
        print(f"   verifier on the {name}'s {len(rows)} judgments: misses {c['miss']:.1%} of gold, "
              f"false alarms {c['false_alarm']:.1%}, precision {c['precision']:.1%}")
    recs = [json.loads(l) for l in open(sonnet.path)]
    print(f"   cost: ${sum(r['cost'] for r in recs):.2f} for {len(recs)} calls (${sum(r['cost'] for r in recs) / len(ev):.4f}/query "
          f"for both arms together); ${sonnet.wasted:.3f} on retried calls")
    print("\n   simulation's prediction for the same eval queries (gold verifier with uniform noise):")
    for lbl, (fn, fp) in (("perfect", (0.0, 0.0)), ("tune-measured noise", (cfg["verifier_miss_tune"], cfg["verifier_false_alarm_tune"]))):
        b = S.simulate("cascade", {"alpha": None}, ev, ids, X, Qe, True, fn, fp)
        l2 = S.simulate(cfg["method"], cfg["hp"], ev, ids, X, Qe, True, fn, fp)
        d, lo, hi, _, _ = S.boot(l2, b, ROUNDS)
        print(f"   {lbl:20s} cascade {S.mean_at(b, ROUNDS):.3f}, loop {S.mean_at(l2, ROUNDS):.3f}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    json.dump({"config": cfg, "results": res, "scores": sc}, open(RUNS / "qac_live_eval.json", "w"))
    print(f"\n   per-query results: runs/{TASK}/qac_live_eval.json")


# ---------------------------------------------------------------- real queries (test-only)

def data_real():
    """All real queries with gold, as qac_sim.setup builds items (no split; gold is used only for scoring)."""
    corpus, queries, excluded = load()
    ids = [d["_id"] for d in corpus]
    pos = {d: i for i, d in enumerate(ids)}
    qrels = load_qrels("qrels.tsv")
    X = np.load(RUNS / "luar_doc_emb.npy").astype(np.float32)
    Qe = np.load(RUNS / "luar_query_emb.npy").astype(np.float32)
    assert X.shape[0] == len(ids) and Qe.shape[0] == len(queries), (X.shape, Qe.shape)
    items = []
    for qi, q in enumerate(queries):
        rel = {d: v for d, v in qrels.get(q["_id"], {}).items() if v > 0}
        if not rel:
            continue
        ban = sorted(pos[d] for d in excluded.get(q["_id"], []) if d in pos)
        gold = {pos[d] for d in rel}
        assert not gold & set(ban), q["_id"]
        items.append({"qid": q["_id"], "qi": qi, "rel": rel, "gold": gold, "ban": np.array(ban, dtype=int)})
    text = {d["_id"]: norm(d["text"]) for d in corpus}
    qtext = [norm(q["text"]) for q in queries]
    return ids, X, Qe, items, text, qtext


def report(items, done, arms, ids, X, Qe, cost, detailed=False):
    sc = {name: {it["qid"]: scored(it, done[it["qid"]]["arms"][name]) for it in items} for name in arms}
    fs = S.exp0(items, ids, X, Qe, [None])[None]
    d, lo, hi, w, l = S.boot(sc["loop"], sc["cascade"], ROUNDS)
    print(f"   [checkpoint: {len(items)} queries, ${cost:.2f}] nDCG@10 first stage {fs[0]:.3f} | cascade "
          f"{S.mean_at(sc['cascade'], ROUNDS):.3f} | loop {S.mean_at(sc['loop'], ROUNDS):.3f} | loop - cascade "
          f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}], better on {w}, worse on {l}", flush=True)
    if not detailed:
        return sc
    print(f"\n   {'':34s} nDCG@10/found @25    nDCG@10/found @50   R@100")
    print(f"   {'first stage (LUAR, no verifier)':34s} {fs[0]:.3f}{'':37s}{fs[1]:.3f}")
    for name, (m, hp) in arms.items():
        s = sc[name]
        print(f"   {name + ' (' + m + ')':34s} {S.mean_at(s, 1):.3f} / {S.mean_at(s, 1, 2):.3f}        "
              f"{S.mean_at(s, 2):.3f} / {S.mean_at(s, 2, 2):.3f}       {S.mean_at(s, 2, 1):.3f}")
    print(f"\n   loop - cascade at budget {S.B * ROUNDS}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}] (paired bootstrap, 10k), "
          f"better on {w}, worse on {l}")
    for name in arms:
        rows = [(y, dd in it["rel"]) for it in items
                for dd, y in zip(done[it["qid"]]["arms"][name]["asked"], done[it["qid"]]["arms"][name]["verdicts"])]
        c = confusion(rows)
        print(f"   verifier on the {name}'s {len(rows)} judgments: misses {c['miss']:.1%} of gold, "
              f"false alarms {c['false_alarm']:.1%}, precision {c['precision']:.1%}")
    return sc


def final(a):
    if TASK != "writing" or not a.final:
        raise SystemExit("the real queries are test-only: OBLIQ_TASK=writing python qac_live.py final --final")
    ftxt = FROZEN.read_text()
    if "## Real-query run" not in ftxt:
        raise SystemExit(f"record the real-query plan in {FROZEN.name} before running")
    cfg = json.loads(re.search(r"^config: (.*)$", ftxt, re.M).group(1))
    assert cfg["budget"] == S.B * ROUNDS and cfg["model"] == MODEL and cfg["effort"] == EFFORT
    ids, X, Qe, items, text, qtext = data_real()
    by = {it["qid"]: it for it in items}
    order = [by[str(q)] for q in np.random.default_rng(ORDER_SEED).permutation(sorted(by))]
    arms = {"cascade": ("cascade", {"alpha": None}), "loop": (cfg["method"], cfg["hp"])}
    for _, hp in arms.values():
        S.transform(X, Qe, hp.get("alpha"))  # fill qac_sim's cache before threads share it
    sonnet = Sonnet(RUNS / "qac_live_final.jsonl", a.max_usd)
    qpath = RUNS / "qac_live_final_queries.jsonl"
    done = {r["qid"]: r for r in map(json.loads, open(qpath))} if qpath.exists() else {}
    print(f"== Real Writing-Style queries ({len(order)}), live Sonnet verifier, frozen {json.dumps(cfg)}; "
          f"{len(done)} already done; cap ${a.max_usd:.2f}, ${sonnet.cost:.2f} recorded so far", flush=True)
    stop = None
    while True:
        todo = [it for it in order if it["qid"] not in done]
        if not todo:
            break
        est = sum(r["cost"] for r in done.values()) / len(done) if done else 0.13
        k = min(a.workers, len(todo))
        while k and sonnet.cost + k * est * 1.3 > a.max_usd:  # never start a query the budget cannot finish
            k -= 1
        if not k:
            stop = f"budget: ${sonnet.cost:.2f} of the ${a.max_usd:.2f} cap spent; next query costs about ${est:.3f}"
            break
        failed = {}
        with ThreadPoolExecutor(k) as ex:
            fut = {ex.submit(process, it, arms, ids, X, Qe, sonnet, qtext[it["qi"]], text): it for it in todo[:k]}
            for f in as_completed(fut):
                it = fut[f]
                try:
                    r = f.result()
                except Exception as e:
                    failed[it["qid"]] = repr(e)
                    continue
                rec = {"qid": it["qid"], "arms": r, "cost": sonnet.qc.get(it["qid"], 0.0)}
                with open(qpath, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                done[it["qid"]] = rec
        report([it for it in order if it["qid"] in done], done, arms, ids, X, Qe, sonnet.cost)
        if failed:
            stop = f"{len(failed)} queries failed (cached verdicts are kept; rerun resumes): {dict(list(failed.items())[:2])}"
            break
    fin = [it for it in order if it["qid"] in done]
    print(f"\n== Stopped: {stop}" if stop else "\n== All queries done")
    if fin:
        report(fin, done, arms, ids, X, Qe, sonnet.cost, detailed=True)
        fs_all = S.exp0(items, ids, X, Qe, [None])[None]
        print(f"   context, not paired: on all {len(items)} queries LUAR alone scores {fs_all[0]:.3f} (this subset: "
              f"{S.exp0(fin, ids, X, Qe, [None])[None][0]:.3f}); the repo's frozen system (LUAR + Sonnet listwise "
              f"rerank of the top 50) scored 0.360 on all {len(items)}")
        print(f"   cost: ${sonnet.cost:.2f} recorded for {sonnet.calls} calls, "
              f"${sum(done[it['qid']]['cost'] for it in fin) / len(fin):.4f}/query for both arms together")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pilot", "select", "run", "final"])
    ap.add_argument("--final", action="store_true", help="required for the real (test-only) queries")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-usd", type=float, default=3.0, help="hard cap on spend recorded in this split's cache")
    a = ap.parse_args()
    if a.cmd != "final" and TASK != "writing_synth2":
        raise SystemExit(f"{a.cmd} runs on the synthetic set only (OBLIQ_TASK=writing_synth2)")
    {"pilot": pilot, "select": select, "run": run, "final": final}[a.cmd](a)
