"""Part E: how the judge's quality drives the Writing-Style pipeline. Same loop, same prompt, different judges.

Each judge replaces Sonnet as the verifier in qac_live's three arms, run by qac_live.execute unchanged:
  cascade   judge LUAR's top 50 in two rounds of 25
  loop      the frozen feedback loop, Rocchio over two rounds of 25 (k = 25)
  robust    robust Rocchio, five rounds of 10 (k = 10), feedback.CANDIDATE_B
Synthetic queries only (writing_synth2): "tune" to choose a judge's settings, "eval" (100 queries) to report.
Real queries are not touched here.

For every judge this records nDCG@10 and R@100 per arm, and the judge's own errors on the documents it was
asked about in the cascade arm (misses = gold judged no, false alarms = non-gold judged yes, precision of yes),
which place it on Hamza's simulated verifier curve (results/verifier_curve.md).

    python judge_ladder.py run --judge prime:google/gemma-4-31b-it --tag gemma4-31b --max-usd 3
    python judge_ladder.py run --judge prime:anthropic/claude-sonnet-5.5:medium --tag sonnet55 --max-usd 20
    python judge_ladder.py threshold --run au8b_full_lr2e-4         # Tinker judge: yes-threshold on the 100 tune queries
    python judge_ladder.py run --judge tinker:au8b_full_lr2e-4@0.8 --tag qwen8b-ft
    python judge_ladder.py table
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ["OBLIQ_TASK"] = "writing_synth2"  # synthetic only, by construction
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import judges  # noqa: E402
import qac_live as L  # noqa: E402
from common import ROOT, load_embeddings, runs_dir  # noqa: E402

CACHE = runs_dir() / "judges"
OUT = ROOT / "results" / "judges"


def confusion(items, res, arm="cascade"):
    pos = neg = miss = fa = yes = yes_gold = 0
    for it in items:
        r = res[it["qid"]][arm]
        for d, y in zip(r["asked"], r["verdicts"]):
            g = d in it["rel"]
            pos += g
            neg += not g
            miss += g and not y
            fa += (not g) and y
            yes += bool(y)
            yes_gold += bool(y) and g
    return {"miss": miss / max(pos, 1), "false_alarm": fa / max(neg, 1), "precision": yes_gold / max(yes, 1),
            "gold_judged": pos, "judged": pos + neg}


def boot_mean(v, n=2000, seed=0):
    v = np.asarray(v)
    rng = np.random.default_rng(seed)
    b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def execute(items, arms, ids, X, Qe, v, text, qtext, workers):
    """qac_live.execute, plus the Style-Embedding vectors robust Rocchio needs (qac_live passes them only on real)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    style = load_embeddings("style")
    L.warm(arms, X, Qe, style)
    res, failed = {}, {}
    with ThreadPoolExecutor(workers) as ex:
        fut = {ex.submit(L.process, it, arms, ids, X, Qe, v, qtext[it["qi"]], text, style): it["qid"] for it in items}
        for i, f in enumerate(as_completed(fut), 1):
            try:
                res[fut[f]] = f.result()
            except Exception as e:
                failed[fut[f]] = repr(e)
            if i % 10 == 0 or i == len(items):
                print(f"   {i}/{len(items)} queries, ${v.cost - v.cost_before:.2f} spent this run", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} queries failed (verdicts are cached; rerun resumes): {dict(list(failed.items())[:3])}")
    return res


def run(a):
    ids, X, Qe, tune, ev, text, qtext = L.data()
    items = {"tune": tune, "eval": ev}[a.split]
    arms = L.arms3()
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    v = judges.make(a.judge, CACHE / f"{a.tag}_{a.split}.jsonl", a.max_usd)
    print(f"== {a.judge} on {len(items)} synthetic {a.split} queries; arms {list(arms)}", flush=True)
    res = execute(items, arms, ids, X, Qe, v, text, qtext, a.workers)
    sc = L.final_scores(items, res, arms)
    out = {"judge": a.judge, "tag": a.tag, "split": a.split, "n": len(items), "arms": {},
           "confusion_cascade": confusion(items, res), "confusion_robust": confusion(items, res, "robust"),
           "usd": round(v.cost - v.cost_before, 4), "tinker_tokens": getattr(v, "tokens", None)}
    for name in arms:
        nd = [sc[name][it["qid"]][0] for it in items]
        rc = [sc[name][it["qid"]][1] for it in items]
        out["arms"][name] = {"ndcg10": boot_mean(nd), "r100": float(np.mean(rc))}
        print(f"   {name:8s} nDCG@10 {out['arms'][name]['ndcg10'][0]:.3f} "
              f"[{out['arms'][name]['ndcg10'][1]:.3f}, {out['arms'][name]['ndcg10'][2]:.3f}]  R@100 {np.mean(rc):.3f}")
    c = out["confusion_cascade"]
    print(f"   judge on the cascade's candidates: miss {c['miss']:.1%}, false alarms {c['false_alarm']:.1%}, "
          f"precision {c['precision']:.1%}; ${out['usd']:.2f}")
    json.dump(out, open(OUT / f"{a.tag}_{a.split}.json", "w"), indent=1)
    json.dump({"per_query": {q: {k: {"ranking": res[q][k]["rankings"][-1][:100], "asked": res[q][k]["asked"],
                                     "verdicts": [int(y) for y in res[q][k]["verdicts"]]} for k in arms} for q in res}},
              open(CACHE / f"{a.tag}_{a.split}_rankings.json", "w"))


def threshold(a):
    """Tinker judge: p(yes) on LUAR's top 50 for every tune query, then the yes-cut with the best cascade."""
    ids, X, Qe, tune, ev, text, qtext = L.data()
    v = judges.TinkerVerifier(CACHE / f"tinker_{a.run}_tune_scan.jsonl", a.run, 0.5)
    import qac_sim as S
    P, Pq = S.transform(X, Qe, None)
    tune = tune[: a.n]
    best = {}
    tops = {}
    for it in tune:
        s = P @ Pq[it["qi"]]
        s[it["ban"]] = -np.inf
        tops[it["qid"]] = [ids[i] for i in np.argsort(-s, kind="stable")[:50]]
        v.judge(it["qid"], qtext[it["qi"]], tops[it["qid"]], text)
    for t in (0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95):
        nd = []
        for it in tune:
            top = tops[it["qid"]]
            yes = [d for d in top if v.p[(it["qid"], d)] >= t]
            order = yes + [d for d in top if d not in set(yes)]
            nd.append(L.ndcg(order, it["rel"]))
        best[t] = float(np.mean(nd))
        g = [v.p[(it["qid"], d)] >= t for it in tune for d in tops[it["qid"]] if d in it["rel"]]
        b = [v.p[(it["qid"], d)] >= t for it in tune for d in tops[it["qid"]] if d not in it["rel"]]
        print(f"   tune t={t}: cascade nDCG@10 {best[t]:.3f}  miss {1 - np.mean(g):.1%}  false alarms {np.mean(b):.1%}")
    t = max(best, key=best.get)
    print(f"== chosen on tune: {t}  ({v.tokens} prompt tokens scored)")
    json.dump({"run": a.run, "threshold": t, "tune_cascade": best}, open(OUT / f"threshold_{a.run}.json", "w"), indent=1)


def table(a):
    rows = [json.load(open(p)) for p in sorted(OUT.glob("*_eval.json")) if not p.name.startswith("rerank_")]
    print(f"{'judge':48s} {'cascade':>8s} {'loop':>8s} {'robust':>8s} | {'miss':>6s} {'f.alarm':>7s} {'prec':>6s} | $")
    for r in sorted(rows, key=lambda r: r["arms"]["robust"]["ndcg10"][0]):
        c = r["confusion_cascade"]
        print(f"{r['judge'][:48]:48s} {r['arms']['cascade']['ndcg10'][0]:8.3f} {r['arms']['loop']['ndcg10'][0]:8.3f} "
              f"{r['arms']['robust']['ndcg10'][0]:8.3f} | {c['miss']:6.1%} {c['false_alarm']:7.1%} {c['precision']:6.1%} | "
              f"{r['usd']:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "threshold", "table"])
    ap.add_argument("--judge")
    ap.add_argument("--tag")
    ap.add_argument("--run", help="threshold: Tinker run name under judge_author/runs/")
    ap.add_argument("--split", default="eval", choices=["tune", "eval"])
    ap.add_argument("--n", type=int, default=100, help="threshold: first n tune queries (there are 100)")
    ap.add_argument("--max-usd", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "run" and not (a.judge and a.tag):
        ap.error("run needs --judge and --tag")
    {"run": run, "threshold": threshold, "table": table}[a.cmd](a)
