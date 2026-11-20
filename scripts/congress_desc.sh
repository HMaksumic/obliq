#!/bin/bash
# Qwen3-8B index-time descriptions for all Congress passages (resumable).
cd "$(dirname "$0")/../src"; export HF_HOME=../.hf TMPDIR=${TMPDIR:-/tmp}
for s in 0 1 2 3 4; do CUDA_VISIBLE_DEVICES=$((1+s)) ../.venv-vllm/bin/python congress_desc.py run --shard $s > ../logs/congress_desc_s$s.log 2>&1 & done
wait; ../.venv/bin/python congress_desc.py merge; echo ALL DONE
