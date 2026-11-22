#!/bin/bash
# Qwen3-8B classifies every problem and query into the Opus taxonomy (one yes/no probe per
# meta-program), reusing pipeline.sh's shard helpers.
set -euo pipefail
cd "$(dirname "$0")"
export HF_HOME=../.hf
PY=../.venv-vllm/bin/python
GPUS=(1 2 3 4 5)
N=${#GPUS[@]}

wait_for() {  # wait_for TAG: block until all N shard outputs exist
  for s in $(seq 0 $((N - 1))); do
    until [ -f "../annotations/$1_s${s}of$N.json" ]; do sleep 30; done
  done
}

shards() {  # shards TAG EXTRA_ARGS...: run N shards in parallel, one per GPU
  local tag=$1; shift
  local pids=()
  for s in $(seq 0 $((N - 1))); do
    CUDA_VISIBLE_DEVICES=${GPUS[$s]} $PY annotate_hf.py --shard $s --nshards $N --tag "$tag" "$@" \
      > "../logs/${tag}_s$s.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || { echo "shard failed: $tag (see logs)"; exit 1; }; done
}

merge_queries() {  # merge_queries TAG: stitch query shards into TAG.npy
  ../.venv/bin/python - "$1" "$N" <<'EOF'
import json, sys, numpy as np
tag, n = sys.argv[1], int(sys.argv[2])
parts = [(np.load(f"../annotations/{tag}_s{s}of{n}.npy"),
          json.load(open(f"../annotations/{tag}_s{s}of{n}.json"))) for s in range(n)]
full = np.zeros((sum(len(m["doc_idx"]) for _, m in parts), parts[0][0].shape[1]), np.float32)
for P, m in parts:
    full[m["doc_idx"]] = P
np.save(f"../annotations/{tag}.npy", full)
print(f"merged {tag}: {full.shape}")
EOF
}

variant() {  # variant launch|wait NAME EXTRA_ARGS...: corpus -> queries -> score
  local mode=$1 name=$2; shift 2
  [ "$mode" = wait ] || shards "qwen3-8b_$name" "$@"
  wait_for "qwen3-8b_$name"
  $PY annotate.py --merge --nshards $N --tag "qwen3-8b_$name"
  shards "q_qwen3-8b_$name" --queries "$@"
  merge_queries "q_qwen3-8b_$name"
  ../.venv/bin/python score.py --doc-ann "annotations/qwen3-8b_$name.npy" \
    --query-ann "annotations/q_qwen3-8b_$name.npy" | tee "../runs/score_$name.txt"
}

TAG=qwen3-8b_tax
shards "$TAG" --bank bank_taxonomy.json
$PY annotate.py --merge --nshards $N --tag "$TAG"
shards "q_$TAG" --bank bank_taxonomy.json --queries
merge_queries "q_$TAG"
echo TAX DONE
