#!/bin/bash
# Frozen configurations, run once on the real (test-only) queries.
cd "$(dirname "$0")/../src"; export HF_HOME=../.hf TMPDIR=${TMPDIR:-/tmp}
for s in 0 1; do
  OBLIQ_TASK=math CUDA_VISIBLE_DEVICES=$((4+s)) ../.venv-vllm/bin/python qwen_rerank.py run --final --variant sketch --shard $s --nshards 2 > ../logs/final_math_s$s.log 2>&1 &
done
OBLIQ_TASK=twitter CUDA_VISIBLE_DEVICES=1 ../.venv/bin/python tw_gloss.py embed > ../logs/final_tw_gloss.log 2>&1
for s in 0 1 2; do
  OBLIQ_TASK=twitter CUDA_VISIBLE_DEVICES=$((1+s)) ../.venv-vllm/bin/python qwen_rerank.py run --final --variant plain --shard $s --nshards 3 > ../logs/final_tw_s$s.log 2>&1 &
done
wait
echo ALL DONE
