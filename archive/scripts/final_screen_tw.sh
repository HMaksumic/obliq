#!/bin/bash
# Frozen screened Twitter configuration on the real (test-only) queries. Produces scores only; no evaluation.
cd "$(dirname "$0")/../src"; source ~/.bashrc >/dev/null 2>&1
export HF_HOME=../.hf TMPDIR=${TMPDIR:-/tmp} OBLIQ_TASK=twitter
for s in 0 1 2 3 4; do
  QRR_K=1000 QRR_FIRST=hyde CUDA_VISIBLE_DEVICES=$((1+s)) ../.venv-vllm/bin/python qwen_rerank.py run --final --variant plain --shard $s --nshards 5 > ../logs/final_screen_s$s.log 2>&1 &
done
wait
../.venv/bin/python tw_rerank.py run --final --first screen --k 100
echo ALL DONE
