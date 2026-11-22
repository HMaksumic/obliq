#!/bin/bash
# Real Congress cascade (frozen config: runs/congress_cascade_FROZEN.md). Stages 1 and 2, four shards each.
cd "$(dirname "$0")/../src"; export HF_HOME=../.hf TMPDIR=${TMPDIR:-/tmp} OBLIQ_TASK=congress
shard() {  # stage shard gpu kv ; retries after OOM (screening resumes from its checkpoint)
  for t in 1 2 3 4; do
    CUDA_VISIBLE_DEVICES=$3 ../.venv-vllm/bin/python cascade.py screen --final --stage $1 --shard $2 --nshards 4 --kv $4 >> ../logs/cascade_real_s$1_$2.log 2>&1 && return
    echo "retry $t" >> ../logs/cascade_real_s$1_$2.log; sleep 60
  done
}
for st in 1 2; do
  kv=$([ $st = 1 ] && echo 60000 || echo 25000)
  shard $st 0 2 $kv & shard $st 1 3 $kv & shard $st 2 5 $kv &
  (while kill -0 2908444 2>/dev/null; do sleep 30; done; shard $st 3 1 $kv) &
  wait
  echo "stage $st done $(date +%T)"
done
../.venv/bin/python cascade.py eval --final
echo CASCADE DONE
