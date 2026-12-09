"""One entry point for the Writing-Style pipeline. Run from anywhere; each step runs its script from src/.

    python src/pipeline.py status                         # what is built, what each frozen run has scored
    python src/pipeline.py data                           # real task + synthetic tuning set
    python src/pipeline.py embed [--real] [luar style]    # first-stage encoders (embed.py)
    python src/pipeline.py baselines [--real]             # BM25 + Qwen3-Embedding (baselines.py)
    python src/pipeline.py sim                            # feedback loop, simulated verifier (qac_sim.py)
    python src/pipeline.py loop pilot|select|run          # feedback loop, live verifier, synthetic (qac_live.py)
    python src/pipeline.py loop final --final --max-usd X # frozen real-query run, resumable
    python src/pipeline.py loop robust --final --backend prime --max-usd X  # run 3: robust Rocchio, resumable
    python src/pipeline.py loop crud --final --backend prime --max-usd X    # run 4: robust Rocchio in LUAR-CRUD space
    python src/pipeline.py loop embed5 --rep R --final --backend prime --max-usd X  # run 5: R = styledistance|style|qwen3
    python src/pipeline.py loop oneshot --final --backend prime --max-usd X # run 6: One-shot baseline, resumable
    python src/pipeline.py listwise <cmd> [--real]        # frozen run 1, listwise rerank (writing_big.py)
    python src/pipeline.py test                           # unit and regression tests

Steps default to the synthetic set (writing_synth2); --real selects the real queries, which every script
still refuses to score without --final. Arguments after the step name are passed through to its script.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from common import REAL, ROOT, SYNTH, data_dir, read_jsonl, runs_dir  # noqa: E402

STEPS = {  # step -> (script, default task or None when the step takes no task)
    "embed": ("embed.py", SYNTH),
    "baselines": ("baselines.py", SYNTH),
    "sim": ("qac_sim.py", SYNTH),
    "loop": ("qac_live.py", None),  # final runs on the real task, everything else on the synthetic set
    "listwise": ("writing_big.py", SYNTH),
}
REAL_RUNS = {"final", "robust", "crud", "embed5", "oneshot"}  # loop commands that score the real queries (runs 2-6)


def run(cmd, task=None):
    env = dict(os.environ, **({"OBLIQ_TASK": task} if task else {}))
    print(f"$ {'OBLIQ_TASK=' + task + ' ' if task else ''}{' '.join(map(str, cmd))}", flush=True)
    r = subprocess.run(cmd, cwd=SRC, env=env)
    if r.returncode:
        sys.exit(r.returncode)


def data(_):
    run(["bash", "get_data.sh"])
    if not (data_dir(SYNTH) / "corpus.jsonl").exists():
        run([sys.executable, "synth_writing.py", "--v2"])
    else:
        print(f"data/{SYNTH}/ exists; delete it to rebuild")


def lines(p):
    return read_jsonl(p) if p.exists() else []


def status(_):
    print("data")
    for t in (REAL, SYNTH):
        d = data_dir(t)
        n = len(lines(d / "queries.jsonl"))
        print(f"   {t:15s} {'ok' if (d / 'corpus.jsonl').exists() else 'missing':8s} {n} queries")
    print("first stage (runs/<task>/)")
    for t in (REAL, SYNTH):
        have = sorted(p.name for p in runs_dir(t).glob("*_doc_emb.npy")) if runs_dir(t).exists() else []
        print(f"   {t:15s} {', '.join(h.replace('_doc_emb.npy', '') for h in have) or 'no embeddings'}")
    print("feedback loop, live verifier")
    for label, t, f in (("pilot (tune)", SYNTH, "qac_live_tune.jsonl"), ("synthetic eval", SYNTH, "qac_live_eval.jsonl"),
                        ("real holdout", REAL, "qac_live_final.jsonl")):
        calls = lines(runs_dir(t) / f)
        print(f"   {label:15s} {len(calls):4d} verifier calls, ${sum(c['cost'] for c in calls):6.2f}", end="")
        if t == REAL:
            done = lines(runs_dir(t) / "qac_live_final_queries.jsonl")
            nq = len(lines(data_dir(t) / "queries.jsonl")) or 512
            per = sum(r["cost"] for r in done) / len(done) if done else 0.14
            print(f", {len(done)}/{nq} queries done; about ${per * (nq - len(done)):.0f} to finish both arms", end="")
        print()
    fr = ROOT / "results" / "qac_live_writing_FROZEN.md"
    if fr.exists():
        cfg = next((l[8:] for l in fr.read_text().splitlines() if l.startswith("config: ")), "?")
        print(f"   frozen config: {cfg}")
    print("listwise run 1 (writing_big/<task>/)")
    for t in (REAL, SYNTH):
        got = sorted(p.stem for p in (ROOT / "writing_big" / t).glob("rerank_*.jsonl"))
        print(f"   {t:15s} {', '.join(got) or 'no rerank outputs here (the GPU machine has them)'}")


def test(rest):
    run([sys.executable, "-m", "unittest", "discover", "-s", str(ROOT / "tests"), *rest])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["status", "data", "test", *STEPS])
    ap.add_argument("--real", action="store_true", help=f"use the real queries ({REAL}) instead of {SYNTH}")
    a, rest = ap.parse_known_args()
    if a.step == "status":
        return status(rest)
    if a.step == "data":
        return data(rest)
    if a.step == "test":
        return test(rest)
    script, task = STEPS[a.step]
    if a.step == "loop":
        task = REAL if rest[:1] and rest[0] in REAL_RUNS or a.real else SYNTH  # qac_live.py refuses pilot/select/run on REAL
    elif a.real:
        task = REAL
    run([sys.executable, script, *rest], task)


if __name__ == "__main__":
    main()
