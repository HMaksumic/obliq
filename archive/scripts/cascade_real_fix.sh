#!/bin/bash
# Recovery for the real Congress cascade: stage-2 shards 1 and 2 OOM'd (other users' jobs) with nothing saved.
# Shard 1 reruns on GPU 3 (small kv); shard 2's queries are split in two (s0of2/s1of2 files, merged by scores())
# and run on GPUs 1 and 2 once the surviving shards 3 and 0 free them. Then eval and the Sonnet stage.
cd "$(dirname "$0")/../src"; export HF_HOME=../.hf TMPDIR=${TMPDIR:-/tmp} OBLIQ_TASK=congress
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() {  # log gpu kv args...
  log=$1 gpu=$2 kv=$3; shift 3
  for t in $(seq 8); do
    CUDA_VISIBLE_DEVICES=$gpu ../.venv-vllm/bin/python cascade.py screen --final --stage 2 --kv $kv "$@" >> $log 2>&1 && return
    echo "retry $t" >> $log; sleep 120
  done
  echo FAILED >> $log
}
Q=../cascade/congress/shard2_qids.json
run ../logs/cascade_real_s2_1b.log 3 10000 --shard 1 --nshards 4 &
(while kill -0 3048759 2>/dev/null; do sleep 30; done; run ../logs/cascade_real_s2_2a.log 1 20000 --shard 0 --nshards 2 --qids $Q) &
(while kill -0 3048755 2>/dev/null; do sleep 30; done; run ../logs/cascade_real_s2_2b.log 2 20000 --shard 1 --nshards 2 --qids $Q) &
wait
grep -q FAILED ../logs/cascade_real_s2_1b.log ../logs/cascade_real_s2_2a.log ../logs/cascade_real_s2_2b.log && { echo "SHARD FAILED"; exit 1; }
../.venv/bin/python cascade.py eval --final
echo "CASCADE FIXED DONE $(date +%T)"
source ~/.bashrc >/dev/null 2>&1
../.venv/bin/python congress_big.py rerank-submit --final --first cascade --variant aligned --k 50
for i in $(seq 180); do
  ../.venv/bin/python congress_big.py rerank-collect --final --first cascade --variant aligned --k 50 > ../logs/cascade_real_collect.txt 2>&1
  grep -q "collected" ../logs/cascade_real_collect.txt && break; sleep 120
done
cat ../logs/cascade_real_collect.txt
../.venv/bin/python congress_big.py eval --final --firsts hyde cascade
echo STAGE3 DONE
