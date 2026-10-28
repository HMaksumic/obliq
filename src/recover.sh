#!/bin/bash
# Redo any missing shard of TAG by splitting it across all GPUs, then join the pieces into the
# normal shard files so pipeline.sh can carry on. Usage: recover.sh TAG EXTRA_ARGS...
set -euo pipefail
cd "$(dirname "$0")"
export HF_HOME=../.hf
PY=../.venv-vllm/bin/python
GPUS=(1 2 3 4 5)
N=5
TAG=$1; shift

# Wait for the hand-launched shards (same TAG) to exit, by PID.
for pid in $(pgrep -f "annotate_hf.py --shard .* --tag $TAG\$" || true); do
  while kill -0 "$pid" 2>/dev/null; do sleep 20; done
done

for s in $(seq 0 $((N - 1))); do
  [ -f "../annotations/${TAG}_s${s}of$N.json" ] && continue
  echo "redoing shard $s of $TAG across ${#GPUS[@]} GPUs"
  pids=()
  for j in $(seq 0 $((${#GPUS[@]} - 1))); do
    CUDA_VISIBLE_DEVICES=${GPUS[$j]} $PY annotate_hf.py --shard $s --nshards $N \
      --sub $j --nsub ${#GPUS[@]} --tag "$TAG" "$@" > "../logs/${TAG}_s${s}_sub$j.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || { echo "sub-shard failed: shard $s"; exit 1; }; done
  ../.venv/bin/python - "$TAG" "$s" "$N" "${#GPUS[@]}" <<'EOF'
import json, sys, numpy as np
tag, s, n, m = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
base = f"../annotations/{tag}_s{s}of{n}"
parts = [(np.load(f"{base}_sub{j}of{m}.npy"), json.load(open(f"{base}_sub{j}of{m}.json")))
         for j in range(m)]
meta = dict(parts[0][1])
order = [i for _, mj in parts for i in mj["doc_idx"]]
P = np.concatenate([p for p, _ in parts])
k = np.argsort(order)  # back to the shard's natural doc order
meta["doc_idx"] = [order[i] for i in k]
for key in ("seconds", "prefix_tokens", "suffix_tokens"):
    meta[key] = sum(mj[key] for _, mj in parts)
np.save(f"{base}.npy", P[k])
json.dump(meta, open(f"{base}.json", "w"))
print(f"joined {m} sub-shards into {base} ({len(order)} docs)")
EOF
done
echo "RECOVER DONE $TAG"
