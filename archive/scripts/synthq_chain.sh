#!/bin/bash
# After the Qwen-written Congress set: first-stage scores, then the recall-at-depth curve.
cd "$(dirname "$0")/../src"; export HF_HOME=../.hf TMPDIR=${TMPDIR:-/tmp}
while pgrep -f "synth_congress_qwen.py --n" > /dev/null; do sleep 30; done
wc -l ../data/congress_synthq/queries.jsonl
export OBLIQ_TASK=congress_synthq
CUDA_VISIBLE_DEVICES=3 ../.venv/bin/python congress_base.py score
source ~/.bashrc >/dev/null 2>&1
CUDA_VISIBLE_DEVICES=3 ../.venv/bin/python congress_big.py hyde
../.venv/bin/python - <<'PY'
import numpy as np, sys
sys.path.insert(0, ".")
from common import load, load_qrels
from score import rrf
R = "../runs/congress_synthq/"
corpus, queries, _ = load(); ids = {d["_id"]: i for i, d in enumerate(corpus)}; qr = load_qrels()
L = lambda n: np.load(R + n + "_scores.npy")
for name, S in (("base", rrf(L("qwen3-0.6b"), L("bm25"))),
                ("Sonnet rewrite", rrf(L("qwen3-0.6b"), L("bm25"), L("hyde_dense"), L("hyde_bm25")))):
    rk = []
    for i, q in enumerate(queries):
        g = ids[next(iter(qr[q["_id"]]))]
        rk.append(int((S[i] > S[i][g]).sum()) + 1)
    rk = np.array(rk)
    print(name, "n", len(rk), " ".join(f"R@{k} {np.mean(rk <= k):.3f}" for k in (10, 100, 1000, 2000, 3000, 5000, 10000)))
PY
echo CHAIN DONE
