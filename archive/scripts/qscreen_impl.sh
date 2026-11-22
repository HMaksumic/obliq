#!/bin/bash
# Qwen3-8B screens the top 1000 of the hyde first stage on synthetic Twitter v2.
cd "$(dirname "$0")/../src"
export HF_HOME=../.hf TMPDIR=${TMPDIR:-/tmp} OBLIQ_TASK=twitter_synth2 QRR_K=1000 QRR_FIRST=hyde
for s in 0 1 2 3 4; do
  CUDA_VISIBLE_DEVICES=$((1+s)) ../.venv-vllm/bin/python qwen_rerank.py run --variant implicit --shard $s --nshards 5 > ../logs/qscreen_impl_s$s.log 2>&1 &
done
wait; echo ALL DONE
