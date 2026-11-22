#!/bin/bash
# Frozen big-model Twitter configuration, run once on the real (test-only) queries.
cd "$(dirname "$0")/../src"; source ~/.bashrc >/dev/null 2>&1
export HF_HOME=../.hf TMPDIR=${TMPDIR:-/tmp} OBLIQ_TASK=twitter
../.venv/bin/python tw_hyde.py generate
CUDA_VISIBLE_DEVICES=1 ../.venv/bin/python tw_hyde.py embed --source sonnet
../.venv/bin/python tw_rerank.py run --final --first hyde --k 100 &
../.venv/bin/python tw_rerank.py run --final --first hyde --k 100 --model claude-haiku-4-5 &
wait
echo ALL DONE
