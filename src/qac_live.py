"""The verifier feedback loop with the live Sonnet verifier (verifier.py), Writing-Style.

Same split, representation and methods as qac_sim.py (LUAR-MUD, seed-0 tune/eval halves of writing_synth2).
Budget 50 per query in 2 rounds of 25, matching the frozen listwise system (one Sonnet call on the top 50).
Within a query, a document is judged once and the verdict is shared by every arm that asks for it. Gold labels
are read only to score results afterwards and to measure the verifier's error rates on the tune split; the
methods never see them.

Synthetic set, in order (each step refuses to redo a later one's work):
    OBLIQ_TASK=writing_synth2 python qac_live.py pilot --n 20   # tune split: verifier error rates and cost
    OBLIQ_TASK=writing_synth2 python qac_live.py select         # simulate on tune at those rates -> FROZEN file
    OBLIQ_TASK=writing_synth2 python qac_live.py run            # eval split, once: cascade vs frozen loop

The One-shot baseline for new runs is ONESHOT (robust Rocchio's space without feedback, run 6), not CASCADE.

Real queries (test-only), with the frozen config; checkpointed after every query, resumes where it stopped:
    OBLIQ_TASK=writing python qac_live.py final --final --max-usd 20
    OBLIQ_TASK=writing python qac_live.py final --final --report-only   # rescore the checkpoints, no API calls
"""
import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date

import numpy as np

import feedback as F
import qac_sim as S
from common import (REAL, ROOT, SYNTH, TASK, gold_items, load, load_embeddings, load_qrels, ndcg, read_jsonl, recall,
                    runs_dir, write_json)
from verifier import BACKENDS, EFFORT, MODEL, PROMPT, Verifier, norm  # noqa: F401 (PROMPT: the frozen prompt)

RUNS = runs_dir()
FROZEN = ROOT / "results" / "qac_live_writing_FROZEN.md"
ROUNDS = 2  # budget 50 = 2 x S.B
BUDGET = S.B * ROUNDS
ORDER_SEED = 0  # real queries are processed in this fixed random order, so any prefix is a random sample
ONESHOT = ("robust", F.ONESHOT_B)  # the One-shot baseline for new runs: robust Rocchio's space, no feedback
# Legacy baseline (raw LUAR's top 50 in 2 calls of 25), kept only so runs 2-4, AuthBench and CrossNews replay as
# recorded. It lacks robust Rocchio's centering, style fusion and hubness term, so it overstates the feedback's gain.
CASCADE = ("cascade", {"alpha": None})
SEED_COST = 0.13  # $/query estimate for both arms before any real query has finished


# ---------------------------------------------------------------- one query, both arms

class Oracle:
    """One arm's view of the live verifier, with qac_sim.Oracle's invariants: no re-asks, no banned docs, budget."""

    def __init__(self, pub, ids, verifier, query, text, budget):
        self.pub, self.ids, self.verifier, self.query, self.text = pub, ids, verifier, query, text
        self.ban, self.budget, self.used, self.asked, self.order = set(pub["ban"].tolist()), budget, 0, set(), []

    def __call__(self, docs):
        docs = [int(d) for d in docs]
        assert len(set(docs)) == len(docs) and not set(docs) & self.asked and not set(docs) & self.ban
        self.used += len(docs)
        assert self.used <= self.budget
        self.asked |= set(docs)
        self.order += docs
        return self.verifier.judge(self.pub["qid"], self.query, [self.ids[d] for d in docs], self.text)


DEFAULT_SCHEDULE = [S.B] * ROUNDS


def process(it, arms, ids, X, Qe, verifier, query, text, style=None):
    """Run every arm on one query. Returns {arm: {asked, verdicts, rankings (one per round)[, counts]}}.

    Arms are (method, hp): a qac_sim.Run method in rounds of 25 + 25, or "robust" (feedback.RobustRocchio, which
    needs style = (Style-Embedding docs, queries) and sets its own schedule). An arm with a non-default schedule
    also records counts, the number of docs judged when each ranking was taken."""
    pub = {k: it[k] for k in ("qid", "qi", "ban")}  # what the methods may see: no gold
    out = {}
    for name, (m, hp) in arms.items():
        if m == "robust":
            run = F.RobustRocchio(hp, pub, X, Qe, *style)
            schedule = run.schedule
        else:
            run, schedule = S.Run(m, hp, pub, X, Qe, S.QUERY_IS_DOC), DEFAULT_SCHEDULE
        orc = Oracle(pub, ids, verifier, query, text, BUDGET)
        rankings, counts = [], []
        for t in range(len(schedule)):
            docs = run.pick(t)
            run.observe(docs, orc(docs))
            rankings.append(run.ranking(ids))
            counts.append(len(orc.order))
        out[name] = {"asked": [ids[d] for d in orc.order], "verdicts": [run.lab[d] for d in orc.order],
                     "rankings": rankings}
        if schedule != DEFAULT_SCHEDULE:
            out[name]["counts"] = counts
    return out


def warm(arms, X, Qe, style=None):
    """Fill qac_sim's and feedback's caches before threads share them."""
    for m, hp in arms.values():
        if m == "robust":
            F.space(X, Qe, *style, hp)
        else:
            S.transform(X, Qe, hp.get("alpha"))


# ---------------------------------------------------------------- scoring and reports

def scored(it, arm):
    """[(nDCG@10, R@100, found) after each round], scored against gold after the fact."""
    rel, gold = it["rel"], set(it["rel"])
    counts = arm.get("counts") or [S.B * (t + 1) for t in range(len(arm["rankings"]))]
    return [(ndcg(r, rel), recall(r, rel, 100), len(set(arm["asked"][:n]) & gold) / len(gold))
            for n, r in zip(counts, arm["rankings"])]


def confusion(rows):
    """rows: (verdict, is_gold) pairs -> miss rate, false-alarm rate, precision, counts."""
    tp = sum(1 for y, g in rows if y and g)
    fn = sum(1 for y, g in rows if not y and g)
    fp = sum(1 for y, g in rows if y and not g)
    tn = sum(1 for y, g in rows if not y and not g)
    return {"miss": fn / max(1, tp + fn), "false_alarm": fp / max(1, fp + tn), "precision": tp / max(1, tp + fp),
            "tp": tp, "fn": fn, "fp": fp, "tn": tn}


def judgments(items, res, name):
    return [(y, d in it["rel"]) for it in items for d, y in zip(res[it["qid"]][name]["asked"], res[it["qid"]][name]["verdicts"])]


def score_all(items, res, arms):
    return {name: {it["qid"]: scored(it, res[it["qid"]][name]) for it in items} for name in arms}


def print_table(items, res, arms, ids, X, Qe):
    """The results table, the paired loop - cascade difference and the verifier's error rates per arm."""
    sc = score_all(items, res, arms)
    fs = S.exp0(items, ids, X, Qe, [None])[None]
    print(f"\n   {'':34s} nDCG@10/found @25    nDCG@10/found @50   R@100")
    print(f"   {'first stage (LUAR, no verifier)':34s} {fs[0]:.3f}{'':37s}{fs[1]:.3f}")
    for name, (m, hp) in arms.items():
        s = sc[name]
        print(f"   {name + ' (' + m + ')':34s} {S.mean_at(s, 1):.3f} / {S.mean_at(s, 1, 2):.3f}        "
              f"{S.mean_at(s, 2):.3f} / {S.mean_at(s, 2, 2):.3f}       {S.mean_at(s, 2, 1):.3f}")
    d, lo, hi, w, l = S.boot(sc["loop"], sc["cascade"], ROUNDS)
    print(f"\n   loop - cascade at budget {BUDGET}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}] (paired bootstrap, 10k), "
          f"better on {w}, worse on {l}")
    for name in arms:
        rows = judgments(items, res, name)
        c = confusion(rows)
        print(f"   verifier on the {name}'s {len(rows)} judgments: misses {c['miss']:.1%} of gold, "
              f"false alarms {c['false_alarm']:.1%}, precision {c['precision']:.1%}")
    return sc


def frozen_config(need_real_plan=False):
    txt = FROZEN.read_text()
    if need_real_plan and "## Real-query run" not in txt:
        raise SystemExit(f"record the real-query plan in {FROZEN.name} before running")
    cfg = json.loads(re.search(r"^config: (.*)$", txt, re.M).group(1))
    assert cfg["budget"] == BUDGET and cfg["model"] == MODEL and cfg["effort"] == EFFORT, cfg
    return cfg


def arms_of(cfg):
    return {"cascade": CASCADE, "loop": (cfg["method"], cfg["hp"])}


# ---------------------------------------------------------------- synthetic set

def data():
    ids, X, Qe, tune, ev = S.setup("luar")
    corpus, queries, _ = load()
    text = {d["_id"]: norm(d["text"]) for d in corpus}
    qtext = [norm(q["text"]) for q in queries]
    return ids, X, Qe, tune, ev, text, qtext


def execute(items, arms, ids, X, Qe, verifier, text, qtext, workers):
    warm(arms, X, Qe)
    res, failed = {}, {}
    with ThreadPoolExecutor(workers) as ex:
        fut = {ex.submit(process, it, arms, ids, X, Qe, verifier, qtext[it["qi"]], text): it["qid"] for it in items}
        for i, f in enumerate(as_completed(fut), 1):
            try:
                res[fut[f]] = f.result()
            except Exception as e:
                failed[fut[f]] = repr(e)
            if i % 10 == 0 or i == len(items):
                print(f"   {i}/{len(items)} queries, ${verifier.cost - verifier.cost_before:.2f} spent this run", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} queries failed (verdicts so far are cached; rerun resumes): "
                         f"{dict(list(failed.items())[:3])}")
    return res


def pilot(a):
    ids, X, Qe, tune, ev, text, qtext = data()
    items = tune[: a.n]
    verifier = Verifier(RUNS / "qac_live_tune.jsonl", a.max_usd, a.backend)
    print(f"== Pilot: today's cascade (LUAR top 50, 2 calls of 25) with Sonnet as verifier; first {len(items)} "
          f"tune queries; model {MODEL}, effort {EFFORT}, backend {a.backend}")
    res = execute(items, {"cascade": CASCADE}, ids, X, Qe, verifier, text, qtext, a.workers)
    rows = judgments(items, res, "cascade")
    c = confusion(rows)
    sc = {it["qid"]: scored(it, res[it["qid"]]["cascade"]) for it in items}
    fs = S.exp0(items, ids, X, Qe, [None])[None]
    qids = {it["qid"] for it in items}
    recs = [r for r in read_jsonl(verifier.path) if r["qid"] in qids]
    print(f"   verifier on {len(rows)} judgments: misses {c['miss']:.1%} of gold ({c['fn']}/{c['tp'] + c['fn']}), "
          f"false alarms on {c['false_alarm']:.1%} of non-gold ({c['fp']}/{c['fp'] + c['tn']}), precision {c['precision']:.1%}")
    print(f"   nDCG@10: first stage {fs[0]:.3f}; cascade @25 {S.mean_at(sc, 1):.3f}, @50 {S.mean_at(sc, 2):.3f}")
    print(f"   cost: ${sum(r['cost'] for r in recs) / len(items):.4f}/query for 50 judged docs "
          f"(mean {np.mean([r['prompt_tokens'] for r in recs]):.0f} prompt / "
          f"{np.mean([r['completion_tokens'] for r in recs]):.0f} completion tokens per call, "
          f"{np.mean([r['reasoning_tokens'] or 0 for r in recs]):.0f} of them reasoning); "
          f"${verifier.wasted:.3f} on retried calls; providers {sorted({str(r['provider']) for r in recs})}")


def measured_noise(tune):
    gold = {it["qid"]: it["rel"] for it in tune}
    path = RUNS / "qac_live_tune.jsonl"
    rows = [(y, d in gold[r["qid"]]) for r in read_jsonl(path) for d, y in zip(r["docs"], r["verdicts"])]
    return confusion(rows)


def select(a):
    if (RUNS / "qac_live_eval.jsonl").exists():
        raise SystemExit("the eval split has already been run against the frozen config; not re-selecting")
    ids, X, Qe, tune, ev, *_ = data()
    c = measured_noise(tune)
    fn, fp = c["miss"], c["false_alarm"]
    print(f"== Select (tune split, simulation, budget {BUDGET}) at the pilot's measured verifier error rates: "
          f"miss {fn:.3f}, false alarm {fp:.4f}")
    e0 = S.exp0(tune, ids, X, Qe, S.ALPHAS)
    best_alpha = max(S.ALPHAS, key=lambda al: (e0[al][0], al is None))  # same rule as qac_sim.py
    base = S.simulate(*CASCADE, tune, ids, X, Qe, S.QUERY_IS_DOC, fn, fp)
    print(f"   cascade (today) {S.mean_at(base, ROUNDS):.3f}")
    best = None
    for m in ("rocchio", "nearest", "logistic"):
        for hp in S.grid(m, best_alpha):
            sc = S.mean_at(S.simulate(m, hp, tune, ids, X, Qe, S.QUERY_IS_DOC, fn, fp), ROUNDS)
            print(f"   {m:9s} {json.dumps(hp):55s} {sc:.3f}", flush=True)
            if best is None or sc > best[0] + 1e-12:
                best = (sc, m, hp)
    sc, m, hp = best
    cfg = {"method": m, "hp": hp, "budget": BUDGET, "batch": S.B, "model": MODEL, "effort": EFFORT,
           "verifier_miss_tune": round(fn, 4), "verifier_false_alarm_tune": round(fp, 4)}
    FROZEN.write_text(
        f"# Frozen: query-as-classifier loop with a live Sonnet verifier, Writing-Style\n\n"
        f"Recorded {date.today()} by `qac_live.py select`, before the eval split is run.\n\n"
        f"- Chosen on the tune split in simulation at the verifier error rates measured in the pilot "
        f"(tune queries only). Simulated tune nDCG@10 at budget {BUDGET}: {sc:.3f}, vs {S.mean_at(base, ROUNDS):.3f} "
        f"for today's cascade.\n"
        f"- Evaluation: the {len(ev)} eval-split queries of {SYNTH}, run once with `qac_live.py run`; "
        f"primary comparison is the loop vs today's cascade (LUAR top 50) with the same verifier, nDCG@10 at budget "
        f"{BUDGET}, paired bootstrap.\n"
        f"- Prompt: `verifier.PROMPT` (writing_big.ALIGNED's criteria, yes/no per candidate).\n\n"
        f"config: {json.dumps(cfg)}\n")
    print(f"\n   frozen: {json.dumps(cfg)}\n   -> {FROZEN.relative_to(ROOT)}")


def run(a):
    cfg = frozen_config()
    ids, X, Qe, tune, ev, text, qtext = data()
    arms = arms_of(cfg)
    verifier = Verifier(RUNS / "qac_live_eval.jsonl", a.max_usd, a.backend)
    print(f"== Eval split ({len(ev)} queries), live Sonnet verifier; frozen {json.dumps(cfg)}")
    res = execute(ev, arms, ids, X, Qe, verifier, text, qtext, a.workers)
    sc = print_table(ev, res, arms, ids, X, Qe)
    recs = read_jsonl(verifier.path)
    print(f"   cost: ${sum(r['cost'] for r in recs):.2f} for {len(recs)} calls (${sum(r['cost'] for r in recs) / len(ev):.4f}/query "
          f"for both arms together); ${verifier.wasted:.3f} on retried calls")
    print("\n   simulation's prediction for the same eval queries (gold verifier with uniform noise):")
    for lbl, (fn, fp) in (("perfect", (0.0, 0.0)), ("tune-measured noise", (cfg["verifier_miss_tune"], cfg["verifier_false_alarm_tune"]))):
        b = S.simulate(*CASCADE, ev, ids, X, Qe, S.QUERY_IS_DOC, fn, fp)
        l2 = S.simulate(cfg["method"], cfg["hp"], ev, ids, X, Qe, S.QUERY_IS_DOC, fn, fp)
        d, lo, hi, _, _ = S.boot(l2, b, ROUNDS)
        print(f"   {lbl:20s} cascade {S.mean_at(b, ROUNDS):.3f}, loop {S.mean_at(l2, ROUNDS):.3f}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    write_json({"config": cfg, "results": res, "scores": sc}, RUNS / "qac_live_eval.json")
    print(f"\n   per-query results: runs/{TASK}/qac_live_eval.json")


# ---------------------------------------------------------------- real queries (test-only)

def data_real(task=REAL, rep="luar"):
    """All real queries with gold, in the fixed processing order (gold is used only for scoring)."""
    corpus, queries, excluded = load(task)
    X, Qe = load_embeddings(rep, task)
    assert X.shape[0] == len(corpus) and Qe.shape[0] == len(queries), (X.shape, Qe.shape)
    ids, items = gold_items(corpus, queries, excluded, load_qrels("qrels.tsv", task))
    by = {it["qid"]: it for it in items}
    order = [by[str(q)] for q in np.random.default_rng(ORDER_SEED).permutation(sorted(by))]
    text = {d["_id"]: norm(d["text"]) for d in corpus}
    qtext = [norm(q["text"]) for q in queries]
    return ids, X, Qe, order, text, qtext


def checkpoint(items, res, arms, ids, X, Qe, cost):
    sc = score_all(items, res, arms)
    fs = S.exp0(items, ids, X, Qe, [None])[None]
    d, lo, hi, w, l = S.boot(sc["loop"], sc["cascade"], ROUNDS)
    print(f"   [checkpoint: {len(items)} queries, ${cost:.2f}] nDCG@10 first stage {fs[0]:.3f} | cascade "
          f"{S.mean_at(sc['cascade'], ROUNDS):.3f} | loop {S.mean_at(sc['loop'], ROUNDS):.3f} | loop - cascade "
          f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}], better on {w}, worse on {l}", flush=True)


def final(a):
    if TASK != REAL or not a.final:
        raise SystemExit(f"the real queries are test-only: OBLIQ_TASK={REAL} python qac_live.py final --final")
    cfg = frozen_config(need_real_plan=True)
    ids, X, Qe, order, text, qtext = data_real()
    arms = arms_of(cfg)
    warm(arms, X, Qe)
    verifier = Verifier(RUNS / "qac_live_final.jsonl", a.max_usd, a.backend)
    qpath = RUNS / "qac_live_final_queries.jsonl"
    done = {r["qid"]: r for r in read_jsonl(qpath)} if qpath.exists() else {}
    res = lambda: {q: r["arms"] for q, r in done.items()}  # noqa: E731
    print(f"== Real Writing-Style queries ({len(order)}), live Sonnet verifier, frozen {json.dumps(cfg)}; "
          f"{len(done)} already done; cap ${a.max_usd:.2f}, ${verifier.cost:.2f} recorded so far", flush=True)
    stop = "report only (--report-only)" if a.report_only else None
    while not stop:
        todo = [it for it in order if it["qid"] not in done]
        if not todo:
            break
        est = sum(r["cost"] for r in done.values()) / len(done) if done else SEED_COST
        k = min(a.workers, len(todo))
        while k and verifier.cost + k * est * 1.3 > a.max_usd:  # never start a query the budget cannot finish
            k -= 1
        if not k:
            stop = f"budget: ${verifier.cost:.2f} of the ${a.max_usd:.2f} cap spent; next query costs about ${est:.3f}"
            break
        failed = {}
        with ThreadPoolExecutor(k) as ex:
            fut = {ex.submit(process, it, arms, ids, X, Qe, verifier, qtext[it["qi"]], text): it for it in todo[:k]}
            for f in as_completed(fut):
                it = fut[f]
                try:
                    r = f.result()
                except Exception as e:
                    failed[it["qid"]] = repr(e)
                    continue
                rec = {"qid": it["qid"], "arms": r, "cost": verifier.qc.get(it["qid"], 0.0)}
                with open(qpath, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                done[it["qid"]] = rec
        checkpoint([it for it in order if it["qid"] in done], res(), arms, ids, X, Qe, verifier.cost)
        if failed:
            stop = f"{len(failed)} queries failed (cached verdicts are kept; rerun resumes): {dict(list(failed.items())[:2])}"
    fin = [it for it in order if it["qid"] in done]
    print(f"\n== Stopped: {stop}" if stop else "\n== All queries done")
    if not fin:
        return
    checkpoint(fin, res(), arms, ids, X, Qe, verifier.cost)
    print_table(fin, res(), arms, ids, X, Qe)
    print(f"   context, not paired: on all {len(order)} queries LUAR alone scores {S.exp0(order, ids, X, Qe, [None])[None][0]:.3f} "
          f"(this subset: {S.exp0(fin, ids, X, Qe, [None])[None][0]:.3f}); the repo's frozen system (LUAR + Sonnet "
          f"listwise rerank of the top 50) scored 0.360 on all {len(order)}")
    print(f"   cost: ${verifier.cost:.2f} recorded for {verifier.calls} calls, "
          f"${sum(done[it['qid']]['cost'] for it in fin) / len(fin):.4f}/query for both arms together")


# ---------------------------------------------------------------- run 3: robust Rocchio (test-only)

PLAN3 = ROOT / "results" / "run3_robust_FROZEN.md"
RUN3_CACHE, RUN3_QUERIES = "qac_live_run3.jsonl", "qac_live_run3_queries.jsonl"
PAIRS3 = (("robust", "loop"), ("robust", "cascade"), ("loop", "cascade"))


def arms3():
    cfg = frozen_config()
    return {"cascade": CASCADE, "loop": (cfg["method"], cfg["hp"]), "robust": ("robust", F.CANDIDATE_B)}


def final_scores(items, res, arms):
    """{arm: {qid: (nDCG@10, R@100, found)}} at the full budget (each arm's last ranking)."""
    return {name: {it["qid"]: scored(it, res[it["qid"]][name])[-1] for it in items} for name in arms}


def paired(a, b, n=10000):
    q = sorted(a)
    d = np.array([a[k][0] - b[k][0] for k in q])
    s = np.random.default_rng(S.SEED).choice(d, size=(n, len(d))).mean(1)
    return d.mean(), np.percentile(s, 2.5), np.percentile(s, 97.5), int((d > 0).sum()), int((d < 0).sum())


def report3(items, res, arms, ids, X, Qe, cost, detailed=False):
    fs = final_scores(items, res, arms)
    first = S.exp0(items, ids, X, Qe, [None])[None][0]
    mean = lambda name, j: float(np.mean([v[j] for v in fs[name].values()]))  # noqa: E731
    line = f"   [checkpoint: {len(items)} queries, ${cost:.2f} new] nDCG@10 LUAR {first:.3f}"
    line += "".join(f" | {name} {mean(name, 0):.3f}" for name in arms)
    d, lo, hi, w, l = paired(fs["robust"], fs["loop"])
    print(line + f" | robust - loop {d:+.3f} [{lo:+.3f}, {hi:+.3f}], better on {w}, worse on {l}", flush=True)
    if not detailed:
        return
    print(f"\n   {'budget 50':34s} nDCG@10   found   R@100")
    for name, (m, _) in arms.items():
        print(f"   {name + ' (' + m + ')':34s} {mean(name, 0):.3f}    {mean(name, 2):.3f}   {mean(name, 1):.3f}")
    print()
    for a_, b_ in PAIRS3:
        d, lo, hi, w, l = paired(fs[a_], fs[b_])
        print(f"   {a_} - {b_}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}] (paired bootstrap, 10k), better on {w}, worse on {l}")
    for name in arms:
        c = confusion(judgments(items, res, name))
        print(f"   verifier on the {name}'s judgments: misses {c['miss']:.1%} of gold, false alarms {c['false_alarm']:.1%}, "
              f"precision {c['precision']:.1%}")


def robust(a):
    """Run 3: cascade, frozen loop and robust Rocchio on the real queries, in run 2's fixed order.

    Verdicts already cached by run 2 (its first 144 queries) are reused, so those queries cost only the docs the
    robust arm adds. Stops when the cap on new spend is reached; resumes from its checkpoints."""
    if TASK != REAL or not a.final:
        raise SystemExit(f"the real queries are test-only: OBLIQ_TASK={REAL} python qac_live.py robust --final")
    if not PLAN3.exists() or "config: " not in PLAN3.read_text():
        raise SystemExit(f"record the run-3 plan in {PLAN3.relative_to(ROOT)} before running")
    plan = json.loads(re.search(r"^config: (.*)$", PLAN3.read_text(), re.M).group(1))
    arms = arms3()
    assert plan["robust"] == F.CANDIDATE_B, "feedback.CANDIDATE_B differs from the recorded plan"
    ids, X, Qe, order, text, qtext = data_real()
    style = load_embeddings("style", REAL)
    warm(arms, X, Qe, style)
    seed = RUNS / "qac_live_final.jsonl"
    verifier = Verifier(RUNS / RUN3_CACHE, a.max_usd, a.backend, seed_paths=[seed] if seed.exists() else [])
    qpath = RUNS / RUN3_QUERIES
    done = {r["qid"]: r for r in read_jsonl(qpath)} if qpath.exists() else {}
    res = lambda: {q: r["arms"] for q, r in done.items()}  # noqa: E731
    print(f"== Run 3, real Writing-Style queries ({len(order)}): arms {json.dumps(arms)}; backend {a.backend}; "
          f"{verifier.seeded} verdicts reused from run 2; {len(done)} queries already done; cap ${a.max_usd:.2f} new, "
          f"${verifier.cost:.2f} spent so far", flush=True)
    stop = "report only (--report-only)" if a.report_only else None
    while not stop:
        todo = [it for it in order if it["qid"] not in done]
        if not todo:
            break
        recent = [done[it["qid"]]["cost"] for it in order if it["qid"] in done][-16:]
        est = max(np.mean(recent) if recent else 0.0, 0.05)
        if len(done) >= 144:  # past run 2's prefix nothing is cached: all three arms pay
            est = max(est, 0.15)
        k = min(a.workers, len(todo))
        while k and verifier.cost + k * est * 1.3 > a.max_usd:
            k -= 1
        if not k:
            stop = f"budget: ${verifier.cost:.2f} of the ${a.max_usd:.2f} cap spent; next query costs about ${est:.3f}"
            break
        failed = {}
        with ThreadPoolExecutor(k) as ex:
            fut = {ex.submit(process, it, arms, ids, X, Qe, verifier, qtext[it["qi"]], text, style): it for it in todo[:k]}
            for f in as_completed(fut):
                it = fut[f]
                try:
                    r = f.result()
                except Exception as e:
                    failed[it["qid"]] = repr(e)
                    continue
                rec = {"qid": it["qid"], "arms": r, "cost": verifier.qc.get(it["qid"], 0.0)}
                with open(qpath, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                done[it["qid"]] = rec
        report3([it for it in order if it["qid"] in done], res(), arms, ids, X, Qe, verifier.cost)
        if failed:
            stop = f"{len(failed)} queries failed (cached verdicts are kept; rerun resumes): {dict(list(failed.items())[:2])}"
    fin = [it for it in order if it["qid"] in done]
    print(f"\n== Stopped: {stop}" if stop else "\n== All queries done")
    if fin:
        assert [it["qid"] for it in fin] == [it["qid"] for it in order[: len(fin)]], "completed set is not a prefix"
        report3(fin, res(), arms, ids, X, Qe, verifier.cost, detailed=True)
        print(f"   LUAR alone: {S.exp0(order, ids, X, Qe, [None])[None][0]:.3f} on all {len(order)}, "
              f"{S.exp0(fin, ids, X, Qe, [None])[None][0]:.3f} on these {len(fin)}")
        print(f"   cost: ${verifier.cost:.2f} new for {verifier.calls} calls, "
              f"${sum(done[it['qid']]['cost'] for it in fin) / len(fin):.4f}/query")


# ---------------------------------------------------------------- run 4: LUAR-CRUD in place of LUAR-MUD

PLAN4 = ROOT / "results" / "run4_luarcrud_FROZEN.md"
RUN4_CACHE, RUN4_QUERIES = "qac_live_run4.jsonl", "qac_live_run4_queries.jsonl"


def arms4():
    return {"cascade": CASCADE, "robust": ("robust", F.CANDIDATE_B)}


def sim_verifier(gold, miss=0.12, fa=0.05, seeds=None):
    """For the cost estimate (no API): cached live verdicts where they exist, else gold-based draws; each new call
    priced from its rebuilt prompt at run 3's measured Prime rate (authbench.estimate)."""
    import random
    from pathlib import Path

    from verifier import PROMPT as P_, Verifier as V_

    class SimVerifier(V_):
        def call(self, qid, query, new, text_):
            c = sorted(new)
            random.Random(qid + "|" + ",".join(c)).shuffle(c)
            prompt = P_.format(k=len(c), query=query, cands="\n\n".join(f"[{j + 1}] {text_[d]}" for j, d in enumerate(c)))
            cost = (0.3127 * len(prompt) + 331) * 2e-6 + 14.5 * len(c) * 10e-6
            ys = [int(random.Random(f"{qid}|{d}").random() >= miss) if d in gold[qid]
                  else int(random.Random(f"{qid}|{d}").random() < fa) for d in new]
            with self.lock:
                self.cost += cost
                self.calls += 1
                self.qc[qid] = self.qc.get(qid, 0.0) + cost
                self.v.update({(qid, d): y for d, y in zip(new, ys)})

    if seeds is None:
        seeds = [RUNS / "qac_live_final.jsonl", RUNS / RUN3_CACHE]
    return SimVerifier(Path("/dev/null/none"), float("inf"), "sim", seed_paths=[s for s in seeds if s.exists()])


def report4(items, res, arms, ids, X, Qe, cost, detailed=False):
    """LUAR-CRUD arms, and paired against run 3's LUAR-MUD arms on the same queries (same verdict cache)."""
    fs = final_scores(items, res, arms)
    r3 = {r["qid"]: r["arms"] for r in read_jsonl(RUNS / RUN3_QUERIES)}
    mud = final_scores(items, r3, ("cascade", "robust"))
    first = S.exp0(items, ids, X, Qe, [None])[None][0]
    _, Xm, Qm, *_ = data_real(rep="luar")
    first_m = S.exp0(items, ids, Xm, Qm, [None])[None][0]
    mean = lambda f, name, j: float(np.mean([v[j] for v in f[name].values()]))  # noqa: E731
    d, lo, hi, w, l = paired(fs["robust"], mud["robust"])
    print(f"   [checkpoint: {len(items)} queries, ${cost:.2f} new] nDCG@10 CRUD alone {first:.3f} | cascade "
          f"{mean(fs, 'cascade', 0):.3f} | robust {mean(fs, 'robust', 0):.3f} | robust CRUD - MUD {d:+.3f} "
          f"[{lo:+.3f}, {hi:+.3f}]", flush=True)
    if not detailed:
        return
    print(f"\n   {'budget 50, nDCG@10 / gold found / R@100':44s} {'LUAR-CRUD':>22s} {'LUAR-MUD (run 3)':>22s}")
    print(f"   {'embedding alone':44s} {first:>22.3f} {first_m:>22.3f}")
    for name in arms:
        c = " / ".join(f"{mean(fs, name, j):.3f}" for j in (0, 2, 1))
        m = " / ".join(f"{mean(mud, name, j):.3f}" for j in (0, 2, 1))
        print(f"   {name:44s} {c:>22s} {m:>22s}")
    print()
    for name in arms:
        d, lo, hi, w, l = paired(fs[name], mud[name])
        print(f"   {name}: CRUD - MUD {d:+.3f} [{lo:+.3f}, {hi:+.3f}] (paired bootstrap, 10k), better on {w}, worse on {l}")
    for f, lab in ((fs, "CRUD"), (mud, "MUD")):
        d, lo, hi, w, l = paired(f["robust"], f["cascade"])
        print(f"   {lab}: robust - cascade {d:+.3f} [{lo:+.3f}, {hi:+.3f}], better on {w}, worse on {l}")
    for name in arms:
        c = confusion(judgments(items, res, name))
        print(f"   verifier on CRUD {name}'s judgments: misses {c['miss']:.1%}, false alarms {c['false_alarm']:.1%}, "
              f"precision {c['precision']:.1%}")


def crud(a):
    """Run 4: cascade and robust Rocchio with LUAR-CRUD as the representation, all real queries in run 2's order.
    Verdicts cached by runs 2 and 3 are reused (same model and prompt), so only documents they never judged cost."""
    if TASK != REAL or not a.final:
        raise SystemExit(f"the real queries are test-only: OBLIQ_TASK={REAL} python qac_live.py crud --final")
    arms = arms4()
    ids, X, Qe, order, text, qtext = data_real(rep="luar_crud")
    style = load_embeddings("style", REAL)
    warm(arms, X, Qe, style)
    if a.estimate:
        gold = {it["qid"]: {ids[g] for g in it["gold"]} for it in order}
        v = sim_verifier(gold)
        for it in order:
            process(it, arms, ids, X, Qe, v, qtext[it["qi"]], text, style)
        print(f"== Run 4 cost estimate (no API): {v.seeded} cached verdicts available; {v.calls} new calls, "
              f"${v.cost:.2f} for {len(order)} queries (${v.cost / len(order):.4f}/query); uncached verdicts simulated "
              f"(miss 12%, false alarm 5%)")
        return
    if not PLAN4.exists() or "config: " not in PLAN4.read_text():
        raise SystemExit(f"record the run-4 plan in {PLAN4.relative_to(ROOT)} before running")
    plan = json.loads(re.search(r"^config: (.*)$", PLAN4.read_text(), re.M).group(1))
    assert plan["robust"] == F.CANDIDATE_B and plan["rep"] == "luar_crud" and plan["backend"] == a.backend
    seeds = [s for s in (RUNS / "qac_live_final.jsonl", RUNS / RUN3_CACHE) if s.exists()]
    verifier = Verifier(RUNS / RUN4_CACHE, a.max_usd, a.backend, seed_paths=seeds)
    qpath = RUNS / RUN4_QUERIES
    done = {r["qid"]: r for r in read_jsonl(qpath)} if qpath.exists() else {}
    res = lambda: {q: r["arms"] for q, r in done.items()}  # noqa: E731
    print(f"== Run 4, LUAR-CRUD, real Writing-Style queries ({len(order)}): arms {json.dumps(arms)}; backend "
          f"{a.backend}; {verifier.seeded} verdicts reused from runs 2-3; {len(done)} queries already done; cap "
          f"${a.max_usd:.2f} new, ${verifier.cost:.2f} spent so far", flush=True)
    stop = "report only (--report-only)" if a.report_only else None
    while not stop:
        todo = [it for it in order if it["qid"] not in done]
        if not todo:
            break
        recent = [done[it["qid"]]["cost"] for it in order if it["qid"] in done][-16:]
        est = max(np.mean(recent) if recent else 0.0, 0.05)
        k = min(a.workers, len(todo))
        while k and verifier.cost + k * est * 1.3 > a.max_usd:
            k -= 1
        if not k:
            stop = f"budget: ${verifier.cost:.2f} of the ${a.max_usd:.2f} cap spent; next query costs about ${est:.3f}"
            break
        failed = {}
        with ThreadPoolExecutor(k) as ex:
            fut = {ex.submit(process, it, arms, ids, X, Qe, verifier, qtext[it["qi"]], text, style): it for it in todo[:k]}
            for f in as_completed(fut):
                it = fut[f]
                try:
                    r = f.result()
                except Exception as e:
                    failed[it["qid"]] = repr(e)
                    continue
                rec = {"qid": it["qid"], "arms": r, "cost": verifier.qc.get(it["qid"], 0.0)}
                with open(qpath, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                done[it["qid"]] = rec
        if len(done) % 64 < k:
            report4([it for it in order if it["qid"] in done], res(), arms, ids, X, Qe, verifier.cost)
        if failed:
            stop = f"{len(failed)} queries failed (cached verdicts are kept; rerun resumes): {dict(list(failed.items())[:2])}"
    fin = [it for it in order if it["qid"] in done]
    print(f"\n== Stopped: {stop}" if stop else "\n== All queries done")
    if fin:
        assert [it["qid"] for it in fin] == [it["qid"] for it in order[: len(fin)]], "completed set is not a prefix"
        report4(fin, res(), arms, ids, X, Qe, verifier.cost, detailed=True)
        print(f"   cost: ${verifier.cost:.2f} new for {verifier.calls} calls, "
              f"${sum(done[it['qid']]['cost'] for it in fin) / len(fin):.4f}/query (cached verdicts free)")


# ---------------------------------------------------------------- run 5: robust Rocchio per embedding (no cascade)

PLAN5 = ROOT / "results" / "run5_embeddings_FROZEN.md"
REPS5 = ("styledistance", "style", "qwen3")


def run5_paths(rep):
    return RUNS / f"qac_live_run5_{rep}.jsonl", RUNS / f"qac_live_run5_{rep}_queries.jsonl"


def run5_seeds(rep):
    """Every earlier live cache on the real queries (same model, prompt and text cut), plus the other run-5 reps'."""
    s = [RUNS / "qac_live_final.jsonl", RUNS / RUN3_CACHE, RUNS / RUN4_CACHE]
    s += [run5_paths(r)[0] for r in REPS5 if r != rep]
    return [p for p in s if p.exists()]


def report5(items, res, rep, ids, X, Qe, cost):
    fs = final_scores(items, res, {"robust": None})["robust"]
    first = S.exp0(items, ids, X, Qe, [None])[None]
    nd = np.array([fs[it["qid"]][0] for it in items])
    s = np.random.default_rng(S.SEED).choice(nd, size=(10000, len(nd))).mean(1)
    c = confusion(judgments(items, res, "robust"))
    print(f"   [{rep}: {len(items)} queries, ${cost:.2f} new] embedding alone nDCG@10 {first[0]:.3f} | robust nDCG@10 "
          f"{nd.mean():.3f} [{np.percentile(s, 2.5):.3f}, {np.percentile(s, 97.5):.3f}] (per-query bootstrap) | found "
          f"{np.mean([fs[it['qid']][2] for it in items]):.3f} | R@100 {np.mean([fs[it['qid']][1] for it in items]):.3f} | "
          f"verifier misses {c['miss']:.1%}, false alarms {c['false_alarm']:.1%}, precision {c['precision']:.1%}",
          flush=True)


def embed5(a):
    """Run 5: robust Rocchio (feedback.CANDIDATE_B, unchanged, Style-Embedding fused at 0.05) with a different
    first-stage embedding, all real queries in run 2's order. Robust arm only. Cached verdicts are reused."""
    if TASK != REAL or not a.final:
        raise SystemExit(f"the real queries are test-only: OBLIQ_TASK={REAL} python qac_live.py embed5 --rep R --final")
    rep = a.rep
    assert rep in REPS5, rep
    arms = {"robust": ("robust", F.CANDIDATE_B)}
    ids, X, Qe, order, text, qtext = data_real(rep=rep)
    style = load_embeddings("style", REAL)
    warm(arms, X, Qe, style)
    if a.estimate:
        gold = {it["qid"]: {ids[g] for g in it["gold"]} for it in order}
        v = sim_verifier(gold, seeds=run5_seeds(rep))
        for it in order:
            process(it, arms, ids, X, Qe, v, qtext[it["qi"]], text, style)
        print(f"== Run 5 cost estimate, {rep} (no API): {v.seeded} cached verdicts available; {v.calls} new calls, "
              f"${v.cost:.2f} for {len(order)} queries (${v.cost / len(order):.4f}/query)")
        return
    if not PLAN5.exists() or "config: " not in PLAN5.read_text():
        raise SystemExit(f"record the run-5 plan in {PLAN5.relative_to(ROOT)} before running")
    plan = json.loads(re.search(r"^config: (.*)$", PLAN5.read_text(), re.M).group(1))
    assert plan["robust"] == F.CANDIDATE_B and plan["backend"] == a.backend and rep in plan["caps_usd"]
    assert a.max_usd <= plan["caps_usd"][rep], f"--max-usd above the approved cap for {rep}"
    cache, qpath = run5_paths(rep)
    verifier = Verifier(cache, a.max_usd, a.backend, seed_paths=run5_seeds(rep))
    done = {r["qid"]: r for r in read_jsonl(qpath)} if qpath.exists() else {}
    res = lambda: {q: r["arms"] for q, r in done.items()}  # noqa: E731
    print(f"== Run 5, {rep}, real Writing-Style queries ({len(order)}): robust only; backend {a.backend}; "
          f"{verifier.seeded} cached verdicts reused; {len(done)} queries already done; cap ${a.max_usd:.2f} new, "
          f"${verifier.cost:.2f} spent so far", flush=True)
    stop = "report only (--report-only)" if a.report_only else None
    while not stop:
        todo = [it for it in order if it["qid"] not in done]
        if not todo:
            break
        recent = [done[it["qid"]]["cost"] for it in order if it["qid"] in done][-16:]
        est = max(np.mean(recent) if recent else 0.0, 0.05)
        k = min(a.workers, len(todo))
        while k and verifier.cost + k * est * 1.3 > a.max_usd:
            k -= 1
        if not k:
            stop = f"budget: ${verifier.cost:.2f} of the ${a.max_usd:.2f} cap spent; next query costs about ${est:.3f}"
            break
        failed = {}
        with ThreadPoolExecutor(k) as ex:
            fut = {ex.submit(process, it, arms, ids, X, Qe, verifier, qtext[it["qi"]], text, style): it for it in todo[:k]}
            for f in as_completed(fut):
                it = fut[f]
                try:
                    r = f.result()
                except Exception as e:
                    failed[it["qid"]] = repr(e)
                    continue
                rec = {"qid": it["qid"], "arms": r, "cost": verifier.qc.get(it["qid"], 0.0)}
                with open(qpath, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                done[it["qid"]] = rec
        if len(done) % 64 < k:
            report5([it for it in order if it["qid"] in done], res(), rep, ids, X, Qe, verifier.cost)
        if failed:
            stop = f"{len(failed)} queries failed (cached verdicts are kept; rerun resumes): {dict(list(failed.items())[:2])}"
    fin = [it for it in order if it["qid"] in done]
    print(f"\n== Stopped: {stop}" if stop else "\n== All queries done")
    if fin:
        assert [it["qid"] for it in fin] == [it["qid"] for it in order[: len(fin)]], "completed set is not a prefix"
        for it in fin:
            asked = res()[it["qid"]]["robust"]["asked"]
            assert len(asked) == len(set(asked)) == BUDGET and not set(asked) & {ids[b] for b in it["ban"]}
        report5(fin, res(), rep, ids, X, Qe, verifier.cost)
        print(f"   cost: ${verifier.cost:.2f} new for {verifier.calls} calls (cached verdicts free)")


# ---------------------------------------------------------------- run 6: one-shot with robust Rocchio's fixes

PLAN6 = ROOT / "results" / "run6_oneshot_robust_FROZEN.md"
RUN6_CACHE, RUN6_QUERIES = "qac_live_run6.jsonl", "qac_live_run6_queries.jsonl"
ONESHOT_B = F.ONESHOT_B


def run6_seeds():
    """Every earlier live cache on the real queries (same model, prompt and text cut)."""
    s = [RUNS / "qac_live_final.jsonl", RUNS / RUN3_CACHE, RUNS / RUN4_CACHE] + [run5_paths(r)[0] for r in REPS5]
    return [p for p in s if p.exists()]


def author_index(items):
    """Query -> author index (connected components of each query's gold and banned docs), for clustered CIs."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for it in items:
        docs = sorted(it["gold"]) + it["ban"].tolist()
        for d in docs[1:]:
            parent[find(docs[0])] = find(d)
    roots = [find(int(it["ban"][0])) for it in items]
    uniq = sorted(set(roots))
    return np.array([uniq.index(r) for r in roots]), len(uniq)


def cl_mean(v, aidx, na, n=10000):
    """Mean of per-query values with a 95% CI resampling authors."""
    v = np.asarray(v, float)
    s, c = np.bincount(aidx, v, na), np.bincount(aidx, None, na)
    b = np.random.default_rng(S.SEED).integers(0, na, (n, na))
    m = s[b].sum(1) / c[b].sum(1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def report6(items, res, ids, X, Qe, cost, detailed=False):
    """One-shot (robust space) against run 3's cascade, frozen loop and robust Rocchio on the same queries."""
    one = final_scores(items, res, ("oneshot",))["oneshot"]
    r3 = final_scores(items, {r["qid"]: r["arms"] for r in read_jsonl(RUNS / RUN3_QUERIES)}, ("cascade", "loop", "robust"))
    fs = {"oneshot": one, **r3}
    q = [it["qid"] for it in items]
    aidx, na = author_index(items)
    m = lambda name, j: cl_mean([fs[name][k][j] for k in q], aidx, na)  # noqa: E731
    d = cl_mean([fs["robust"][k][0] - one[k][0] for k in q], aidx, na)
    print(f"   [checkpoint: {len(items)} queries, ${cost:.2f} new] nDCG@10 one-shot (robust space) {m('oneshot', 0)[0]:.3f} | "
          f"cascade {m('cascade', 0)[0]:.3f} | robust {m('robust', 0)[0]:.3f} | robust - one-shot {d[0]:+.3f} "
          f"[{d[1]:+.3f}, {d[2]:+.3f}] (authors)", flush=True)
    if not detailed:
        return
    first = S.exp0(items, ids, X, Qe, [None])[None][0]
    fmt = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"  # noqa: E731
    print(f"\n   budget 50, {len(items)} queries, 95% CIs over {na} authors   {'nDCG@10':>22s} {'gold found':>22s} {'R@100':>22s}")
    print(f"   {'LUAR alone':44s} {first:>22.3f}")
    for name, lab in (("cascade", "one-shot, LUAR top 50 (run 3 cascade)"), ("oneshot", "one-shot, robust space (run 6)"),
                      ("loop", "plain Rocchio, 25+25 (run 3 loop)"), ("robust", "robust Rocchio (run 3)")):
        print(f"   {lab:44s} {fmt(m(name, 0)):>22s} {fmt(m(name, 2)):>22s} {fmt(m(name, 1)):>22s}")
    print()
    for a_, b_ in (("robust", "oneshot"), ("oneshot", "cascade"), ("robust", "cascade"), ("loop", "oneshot")):
        dv = [fs[a_][k][0] - fs[b_][k][0] for k in q]
        c = cl_mean(dv, aidx, na)
        _, lo, hi, w, l = paired(fs[a_], fs[b_])
        print(f"   {a_} - {b_}: {c[0]:+.3f}, authors [{c[1]:+.3f}, {c[2]:+.3f}], queries [{lo:+.3f}, {hi:+.3f}]; "
              f"better on {w}, worse on {l}")
    c = confusion(judgments(items, res, "oneshot"))
    print(f"   verifier on the one-shot's judgments: misses {c['miss']:.1%} of gold, false alarms {c['false_alarm']:.1%}, "
          f"precision {c['precision']:.1%}")


def oneshot(a):
    """Run 6: one-shot (no feedback) with robust Rocchio's representation, hubness correction and batching, all real
    queries in run 2's order; paired against run 3. Cached verdicts are reused, so only unjudged docs cost."""
    if TASK != REAL or not a.final:
        raise SystemExit(f"the real queries are test-only: OBLIQ_TASK={REAL} python qac_live.py oneshot --final")
    arms = {"oneshot": ONESHOT}
    ids, X, Qe, order, text, qtext = data_real()
    style = load_embeddings("style", REAL)
    warm(arms, X, Qe, style)
    if a.estimate:
        gold = {it["qid"]: {ids[g] for g in it["gold"]} for it in order}
        v = sim_verifier(gold, seeds=run6_seeds())
        for it in order:
            process(it, arms, ids, X, Qe, v, qtext[it["qi"]], text, style)
        print(f"== Run 6 cost estimate (no API): {v.seeded} cached verdicts available; {v.calls} new calls, "
              f"${v.cost:.2f} for {len(order)} queries (${v.cost / len(order):.4f}/query)")
        return
    if not PLAN6.exists() or "config: " not in PLAN6.read_text():
        raise SystemExit(f"record the run-6 plan in {PLAN6.relative_to(ROOT)} before running")
    plan = json.loads(re.search(r"^config: (.*)$", PLAN6.read_text(), re.M).group(1))
    assert plan["oneshot"] == ONESHOT_B and plan["backend"] == a.backend and a.max_usd <= plan["cap_usd"]
    verifier = Verifier(RUNS / RUN6_CACHE, a.max_usd, a.backend, seed_paths=run6_seeds())
    qpath = RUNS / RUN6_QUERIES
    done = {r["qid"]: r for r in read_jsonl(qpath)} if qpath.exists() else {}
    res = lambda: {q: r["arms"] for q, r in done.items()}  # noqa: E731
    print(f"== Run 6, one-shot in robust Rocchio's space, real Writing-Style queries ({len(order)}): arms "
          f"{json.dumps(arms)}; backend {a.backend}; {verifier.seeded} cached verdicts reused; {len(done)} queries "
          f"already done; cap ${a.max_usd:.2f} new, ${verifier.cost:.2f} spent so far", flush=True)
    stop = "report only (--report-only)" if a.report_only else None
    while not stop:
        todo = [it for it in order if it["qid"] not in done]
        if not todo:
            break
        recent = [done[it["qid"]]["cost"] for it in order if it["qid"] in done][-16:]
        est = max(np.mean(recent) if recent else 0.0, 0.05)
        k = min(a.workers, len(todo))
        while k and verifier.cost + k * est * 1.3 > a.max_usd:
            k -= 1
        if not k:
            stop = f"budget: ${verifier.cost:.2f} of the ${a.max_usd:.2f} cap spent; next query costs about ${est:.3f}"
            break
        failed = {}
        with ThreadPoolExecutor(k) as ex:
            fut = {ex.submit(process, it, arms, ids, X, Qe, verifier, qtext[it["qi"]], text, style): it for it in todo[:k]}
            for f in as_completed(fut):
                it = fut[f]
                try:
                    r = f.result()
                except Exception as e:
                    failed[it["qid"]] = repr(e)
                    continue
                rec = {"qid": it["qid"], "arms": r, "cost": verifier.qc.get(it["qid"], 0.0)}
                with open(qpath, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                done[it["qid"]] = rec
        if len(done) % 64 < k:
            report6([it for it in order if it["qid"] in done], res(), ids, X, Qe, verifier.cost)
        if failed:
            stop = f"{len(failed)} queries failed (cached verdicts are kept; rerun resumes): {dict(list(failed.items())[:2])}"
    fin = [it for it in order if it["qid"] in done]
    print(f"\n== Stopped: {stop}" if stop else "\n== All queries done")
    if fin:
        assert [it["qid"] for it in fin] == [it["qid"] for it in order[: len(fin)]], "completed set is not a prefix"
        r3 = {r["qid"]: r["arms"] for r in read_jsonl(RUNS / RUN3_QUERIES)}
        for it in fin:
            asked = res()[it["qid"]]["oneshot"]["asked"]
            assert len(asked) == len(set(asked)) == BUDGET and not set(asked) & {ids[b] for b in it["ban"]}
            # before any feedback robust Rocchio ranks by the same static score: its first 10 picks must match
            assert asked[:10] == r3[it["qid"]]["robust"]["asked"][:10], it["qid"]
        report6(fin, res(), ids, X, Qe, verifier.cost, detailed=True)
        print(f"   cost: ${verifier.cost:.2f} new for {verifier.calls} calls (cached verdicts free)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["pilot", "select", "run", "final", "robust", "crud", "embed5", "oneshot"])
    ap.add_argument("--rep", default="styledistance", help="embed5: first-stage embedding")
    ap.add_argument("--estimate", action="store_true", help="crud: cost estimate with simulated verdicts, no API")
    ap.add_argument("--final", action="store_true", help="required for the real (test-only) queries")
    ap.add_argument("--n", type=int, default=20, help="pilot: number of tune queries")
    ap.add_argument("--workers", type=int, default=8, help="queries judged in parallel")
    ap.add_argument("--max-usd", type=float, default=3.0, help="hard cap on spend recorded in this step's cache")
    ap.add_argument("--backend", default="openrouter", choices=sorted(BACKENDS),
                    help="API for the verifier; record a switch in the FROZEN file before a real run")
    ap.add_argument("--report-only", action="store_true", help="final: rescore the checkpoints without calling the API")
    a = ap.parse_args()
    if TASK not in (SYNTH, REAL):
        raise SystemExit(f"{TASK}: qac_live.py commands are Writing-Style only (authbench.py reuses its arms)")
    if a.cmd not in ("final", "robust", "crud", "embed5", "oneshot") and TASK != SYNTH:
        raise SystemExit(f"{a.cmd} runs on the synthetic set only (OBLIQ_TASK={SYNTH})")
    {"pilot": pilot, "select": select, "run": run, "final": final, "robust": robust, "crud": crud, "embed5": embed5,
     "oneshot": oneshot}[a.cmd](a)
