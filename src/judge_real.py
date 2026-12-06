"""Parts E and D on the 512 REAL Writing-Style queries, exactly as recorded in results/judges_real_FROZEN.md.

Refuses to run unless --final is given, the plan says "Status: APPROVED", and the judge (or rerank) settings
match the plan's config line. Queries go in run 2's fixed order (qac_live.data_real); a query counts only when
all three arms finish it, so the finished set is always a prefix of that order. Checkpoints resume a crashed run.

    python judge_real.py run --final --tag qwen8b-distill --max-usd 0
    python judge_real.py run --final --tag gemma4-31b --max-usd 8
    python judge_real.py run --final --tag sonnet55 --max-usd 0         # replays Hamza's run-3 verdicts only
    python judge_real.py rerank --final --max-usd 35                    # Sonnet listwise over the Sonnet loop
    python judge_real.py report --tags qwen8b-distill gemma4-31b haiku45 sonnet55
"""
import argparse
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ["OBLIQ_TASK"] = "writing"  # the real queries
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import common  # noqa: E402
import feedback as F  # noqa: E402
import judges  # noqa: E402
import qac_live as L  # noqa: E402
import verifier as V  # noqa: E402
from common import ROOT, load_embeddings  # noqa: E402

assert common.TASK == "writing", common.TASK
PLAN = ROOT / "results" / "judges_real_FROZEN.md"
RUNS = common.runs_dir()  # runs/writing
OUT = RUNS / "judges"


def plan():
    t = PLAN.read_text()
    if "Status: APPROVED" not in t:
        raise SystemExit(f"{PLAN.relative_to(ROOT)} is not approved; nothing runs on real queries before it is")
    cfg = json.loads(re.search(r"^config: (.*)$", t, re.M).group(1))
    assert cfg["arms"]["robust"] == F.CANDIDATE_B, "feedback.CANDIDATE_B differs from the plan"
    return cfg


def authors(order):
    """Query author = connected component of each query's gold and banned docs (as artifact_audit.py)."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for it in order:
        docs = sorted(it["gold"]) + list(it["ban"])
        for d in docs[1:]:
            parent[find(docs[0])] = find(d)
    return {it["qid"]: find(int(it["ban"][0])) for it in order}


def make_verifier(tag, spec, max_usd):
    path = OUT / f"{tag}_real.jsonl"
    if spec.startswith("replay"):  # Sonnet: Hamza's run-2/3 verdicts only; any uncached doc stops the run
        seeds = [RUNS / L.RUN3_CACHE, RUNS / "qac_live_final.jsonl"]
        if not seeds[0].exists():
            raise SystemExit(f"missing {seeds[0]}: ask Hamza for his run-3 cache (runs/ is gitignored)")
        return V.Verifier(path, 0.0, judges.PrimeJudge("anthropic/claude-sonnet-5.5", "medium"),
                          seed_paths=[s for s in seeds if s.exists()])
    return judges.make(spec, path, max_usd)


def run(a):
    cfg = plan()
    spec = cfg["judges"].get(a.tag)
    if spec is None:
        raise SystemExit(f"{a.tag} is not a judge in the plan: {list(cfg['judges'])}")
    cap = cfg["caps_usd"].get(a.tag, 0.0)
    if a.max_usd > cap:
        raise SystemExit(f"--max-usd {a.max_usd} is above the plan's cap for {a.tag} (${cap})")
    ids, X, Qe, order, text, qtext = L.data_real()
    style = load_embeddings("style", common.REAL)
    arms = L.arms3()
    L.warm(arms, X, Qe, style)
    OUT.mkdir(parents=True, exist_ok=True)
    v = make_verifier(a.tag, spec, a.max_usd)
    qpath = OUT / f"{a.tag}_real_queries.jsonl"
    done = {r["qid"]: r for r in map(json.loads, open(qpath))} if qpath.exists() else {}
    print(f"== {a.tag} ({spec}) on {len(order)} real queries; {len(done)} already done; cap ${a.max_usd:.2f}", flush=True)
    stop = None
    while not stop:
        todo = [it for it in order if it["qid"] not in done]
        if not todo:
            break
        recent = [done[it["qid"]]["cost"] for it in order if it["qid"] in done][-16:]
        est = max(np.mean(recent) if recent else 0.0, 0.01 if a.max_usd else 0.0)
        k = min(a.workers, len(todo))
        while a.max_usd and k and (v.cost - v.cost_before) + k * est * 1.3 > a.max_usd:
            k -= 1
        if not k:
            stop = f"budget: ${v.cost - v.cost_before:.2f} of ${a.max_usd:.2f}"
            break
        batch, failed = todo[:k], {}
        before = v.cost
        with ThreadPoolExecutor(k) as ex:
            fut = {ex.submit(L.process, it, arms, ids, X, Qe, v, qtext[it["qi"]], text, style): it for it in batch}
            got = {}
            for f in as_completed(fut):
                try:
                    got[fut[f]["qid"]] = f.result()
                except Exception as e:
                    failed[fut[f]["qid"]] = repr(e)[:300]
        per = (v.cost - before) / max(len(got), 1)
        with open(qpath, "a") as fh:  # keep the prefix: only queries before the first failure are recorded
            for it in batch:
                if it["qid"] in failed:
                    break
                rec = {"qid": it["qid"], "arms": {n: {"asked": r["asked"], "verdicts": [int(y) for y in r["verdicts"]],
                                                      "ranking": r["rankings"][-1][:100]}
                                                  for n, r in got[it["qid"]].items()}, "cost": per}
                done[it["qid"]] = rec
                fh.write(json.dumps(rec) + "\n")
        if failed:
            stop = f"{len(failed)} queries failed: {list(failed.items())[:2]}"
        if len(done) % 32 < k:
            print(f"   {len(done)}/{len(order)} queries, ${v.cost - v.cost_before:.2f}", flush=True)
    print(f"== stopped: {stop or 'all done'}; {len(done)} queries; ${v.cost - v.cost_before:.2f} new"
          + (f"; {v.tokens} Tinker prompt tokens" if hasattr(v, "tokens") else ""), flush=True)


def rerank(a):
    cfg = plan()
    rc = dict(cfg["rerank"])
    cap = cfg["caps_usd"]["rerank"]
    if a.loop and a.loop != rc["loop"]:  # a second rerank, allowed only by an addendum to the plan
        m = re.search(r"^addendum: (.*)$", PLAN.read_text(), re.M)
        extra = json.loads(m.group(1))["rerank_loops"] if m else {}
        if a.loop not in extra:
            raise SystemExit(f"no rerank over {a.loop} in the plan or its addendum")
        rc["loop"], cap = a.loop, extra[a.loop]["cap_usd"]
    if a.max_usd > cap:
        raise SystemExit(f"--max-usd above the plan's rerank cap (${cap})")
    import threading
    from rerank_final import call  # noqa: E402  (its env line runs after common is loaded; TASK stays writing)
    from writing_big import ALIGNED
    assert common.TASK == "writing"
    ids, X, Qe, order, text, qtext = L.data_real()
    by = {it["qid"]: it for it in order}
    R = {r["qid"]: r for r in map(json.loads, open(OUT / f"{rc['loop']}_real_queries.jsonl"))}
    model = rc["model"]
    path = OUT / f"rerank_{rc['loop']}_k{rc['k']}_real.jsonl"
    done = {r["qid"]: r for r in map(json.loads, open(path))} if path.exists() else {}
    spent = sum(r["usd"] for r in done.values())
    price = judges.prime_prices()[model]
    lock = threading.Lock()

    def one(q):
        nonlocal spent
        with lock:
            if q in done or spent >= a.max_usd:
                return
        base = R[q]["arms"][rc["arm"]]["ranking"]
        c = random.Random(q).sample(base[: rc["k"]], min(rc["k"], len(base)))
        body = "\n\n".join(f"[{j + 1}] {text[d][:3000]}" for j, d in enumerate(c))
        o, usd = call(model, rc["effort"], ALIGNED.format(k=len(c), query=qtext[by[q]["qi"]][:3000], cands=body), price)
        ranked = list(dict.fromkeys(c[j - 1] for j in o if isinstance(j, int) and 1 <= j <= len(c)))
        ranked += [d for d in c if d not in set(ranked)]
        with lock:
            done[q] = {"qid": q, "order": ranked, "usd": usd}
            spent += usd
            with open(path, "a") as f:
                f.write(json.dumps(done[q]) + "\n")

    qs = [it["qid"] for it in order if it["qid"] in R]  # the Sonnet loop's finished prefix
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda q: _safe(one, q), qs))
    print(f"== reranked {len(done)}/{len(qs)} real queries, ${spent:.2f}")
    rerank_report(rc, R, done, order)


def rerank_report(rc, R, done, order):
    """loop vs free (the LLM order replaces the top k) vs verdicts (yes kept on top, LLM order within groups)."""
    au = authors(order)
    its = [it for it in order if it["qid"] in done]
    sc = {s: [] for s in ("loop", "free", "verdicts")}
    for it in its:
        x = R[it["qid"]]["arms"][rc["arm"]]
        base, new = x["ranking"], done[it["qid"]]["order"]
        yes = {d for d, v in zip(x["asked"], x["verdicts"]) if v}
        rest = [d for d in base if d not in set(new)]  # same definitions as rerank_final.py (synthetic)
        sc["loop"].append(L.ndcg(base, it["rel"]))
        sc["free"].append(L.ndcg(new + rest, it["rel"]))
        sc["verdicts"].append(L.ndcg([d for d in new if d in yes] + [d for d in new if d not in yes] + rest, it["rel"]))
    g = [au[it["qid"]] for it in its]
    print(f"== {rc['arm']} arm of {rc['loop']}, Sonnet listwise over its top {rc['k']}; {len(its)} real queries, "
          f"{len(set(g))} authors; CIs over authors")
    for s, v in sc.items():
        m, lo, hi = boot(v, g)
        line = f"   {s:8s} nDCG@10 {m:.3f} [{lo:.3f}, {hi:.3f}]"
        if s != "loop":
            dm, dlo, dhi = boot(np.array(v) - np.array(sc["loop"]), g)
            line += f"   vs loop {dm:+.3f} [{dlo:+.3f}, {dhi:+.3f}]"
        print(line)


def _safe(f, x):
    try:
        f(x)
    except Exception as e:
        print(f"   {x}: {e!r}"[:300], flush=True)


def boot(vals, groups, n=10000, seed=0):
    """Mean and 95% CI; resamples groups (authors) when given, else queries."""
    v = np.asarray(vals)
    rng = np.random.default_rng(seed)
    if groups is None:
        b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    else:
        g = np.asarray(groups)
        u = np.unique(g)
        idx = {x: np.flatnonzero(g == x) for x in u}
        b = [v[np.concatenate([idx[x] for x in rng.choice(u, len(u))])].mean() for _ in range(n)]
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def report(a):
    ids, X, Qe, order, text, qtext = L.data_real()
    au = authors(order)
    Q = {t: {r["qid"]: r for r in map(json.loads, open(OUT / f"{t}_real_queries.jsonl"))} for t in a.tags
         if (OUT / f"{t}_real_queries.jsonl").exists()}
    common_q = [it for it in order if all(it["qid"] in Q[t] for t in Q)]
    print(f"== {len(common_q)} real queries finished by every judge in {list(Q)}; "
          f"{len({au[it['qid']] for it in common_q})} authors. CIs: [authors] / [queries]")
    nd = {}
    for t in Q:
        nd[t] = {}
        print(f"\n-- {t}")
        for arm in ("cascade", "loop", "robust"):
            s = [L.ndcg(Q[t][it["qid"]]["arms"][arm]["ranking"], it["rel"]) for it in common_q]
            r = [L.recall(Q[t][it["qid"]]["arms"][arm]["ranking"], it["rel"], 100) for it in common_q]
            nd[t][arm] = s
            m, lo, hi = boot(s, [au[it["qid"]] for it in common_q])
            print(f"   {arm:8s} nDCG@10 {m:.3f} [{lo:.3f}, {hi:.3f}]  R@100 {np.mean(r):.3f}")
        pos = neg = miss = fa = yes = yg = 0
        for it in common_q:
            c = Q[t][it["qid"]]["arms"]["cascade"]
            for d, y in zip(c["asked"], c["verdicts"]):
                g = d in it["rel"]
                pos += g
                neg += not g
                miss += g and not y
                fa += (not g) and y
                yes += y
                yg += y and g
        print(f"   judge on the cascade's candidates: miss {miss / max(pos, 1):.1%}, false alarms {fa / max(neg, 1):.1%}, "
              f"precision {yg / max(yes, 1):.1%}")
    grp = [au[it["qid"]] for it in common_q]
    if a.vs in nd:
        print(f"\n== robust nDCG@10, paired differences vs {a.vs}")
        for t in nd:
            if t != a.vs:
                d = np.array(nd[a.vs]["robust"]) - np.array(nd[t]["robust"])
                m, lo, hi = boot(d, grp)
                _, qlo, qhi = boot(d, None)
                print(f"   {a.vs} - {t}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}] / [{qlo:+.3f}, {qhi:+.3f}]")


def summary(a):
    """results/judges/real_summary.json: per judge and arm, nDCG@10 and R@100 with author CIs, the judge's error
    rates on the cascade, and any finished rerank. Read by make_judge_slides.py."""
    ids, X, Qe, order, text, qtext = L.data_real()
    au = authors(order)
    out = {"judges": {}, "reranks": {}}
    for t in a.tags:
        f = OUT / f"{t}_real_queries.jsonl"
        if not f.exists():
            continue
        Q = {r["qid"]: r for r in map(json.loads, open(f))}
        its = [it for it in order if it["qid"] in Q]
        g = [au[it["qid"]] for it in its]
        J = out["judges"][t] = {"n": len(its), "authors": len(set(g)), "usd": round(sum(Q[q].get("cost", 0) for q in Q), 2)}
        for arm in ("cascade", "loop", "robust"):
            s = [L.ndcg(Q[it["qid"]]["arms"][arm]["ranking"], it["rel"]) for it in its]
            r = [L.recall(Q[it["qid"]]["arms"][arm]["ranking"], it["rel"], 100) for it in its]
            J[arm] = {"ndcg10": boot(s, g), "r100": boot(r, g)}
        c = [(d in it["rel"], y) for it in its for d, y in zip(Q[it["qid"]]["arms"]["cascade"]["asked"],
                                                                 Q[it["qid"]]["arms"]["cascade"]["verdicts"])]
        pos, neg = sum(x for x, _ in c), sum(not x for x, _ in c)
        J["miss"] = sum(x and not y for x, y in c) / pos
        J["false_alarm"] = sum((not x) and y for x, y in c) / neg
        J["precision"] = sum(x and y for x, y in c) / max(sum(y for _, y in c), 1)
    P, Pq = L.S.transform(X, Qe, None)  # LUAR alone, no judge: the first stage as in qac_live.checkpoint
    nd, rc = [], []
    for it in order:
        s = P @ Pq[it["qi"]]
        s[it["ban"]] = -np.inf
        r = [ids[i] for i in np.argsort(-s, kind="stable")[:100]]
        nd.append(L.ndcg(r, it["rel"]))
        rc.append(L.recall(r, it["rel"], 100))
    g = [au[it["qid"]] for it in order]
    out["luar"] = {"ndcg10": boot(nd, g), "r100": boot(rc, g)}
    for f in sorted(OUT.glob("rerank_*_real.jsonl")):
        loop = f.stem[len("rerank_"):].rsplit("_k", 1)[0]
        cfg = plan()["rerank"]
        R = {r["qid"]: r for r in map(json.loads, open(OUT / f"{loop}_real_queries.jsonl"))}
        done = {r["qid"]: r for r in map(json.loads, open(f))}
        its = [it for it in order if it["qid"] in done]
        g = [au[it["qid"]] for it in its]
        sc = {s: [] for s in ("loop", "free", "verdicts")}
        for it in its:
            x = R[it["qid"]]["arms"][cfg["arm"]]
            base, new = x["ranking"], done[it["qid"]]["order"]
            yes = {d for d, v in zip(x["asked"], x["verdicts"]) if v}
            rest = [d for d in base if d not in set(new)]
            sc["loop"].append(L.ndcg(base, it["rel"]))
            sc["free"].append(L.ndcg(new + rest, it["rel"]))
            sc["verdicts"].append(L.ndcg([d for d in new if d in yes] + [d for d in new if d not in yes] + rest, it["rel"]))
        out["reranks"][loop] = {"n": len(its), "usd": round(sum(r["usd"] for r in done.values()), 2),
                                **{s: boot(v, g) for s, v in sc.items()},
                                **{f"{s}_minus_loop": boot(np.array(sc[s]) - np.array(sc["loop"]), g)
                                   for s in ("free", "verdicts")}}
    p = ROOT / "results" / "judges" / "real_summary.json"
    p.write_text(json.dumps(out, indent=1, default=float))
    print("->", p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "rerank", "report", "summary"])
    ap.add_argument("--final", action="store_true", help="required: these are the real test queries")
    ap.add_argument("--tag")
    ap.add_argument("--loop", help="rerank: whose rankings (default: the plan's; others need the addendum)")
    ap.add_argument("--tags", nargs="*", default=[])
    ap.add_argument("--vs", default="qwen8b-distill")
    ap.add_argument("--max-usd", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.cmd in ("run", "rerank") and not a.final:
        raise SystemExit("the real queries are test-only: add --final (and approve the plan first)")
    {"run": run, "rerank": rerank, "report": report, "summary": summary}[a.cmd](a)
