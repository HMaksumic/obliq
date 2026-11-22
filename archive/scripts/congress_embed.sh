#!/bin/bash
cd "$(dirname "$0")/../src"; export HF_HOME=../.hf TMPDIR=${TMPDIR:-/tmp}
for s in 0 1 2 3 4; do CUDA_VISIBLE_DEVICES=$((1+s)) ../.venv/bin/python congress_base.py embed --shard $s > ../logs/congress_emb_s$s.log 2>&1 & done
wait; ../.venv/bin/python congress_base.py merge
OBLIQ_TASK=congress CUDA_VISIBLE_DEVICES=1 ../.venv/bin/python congress_base.py score
echo ALL DONE
