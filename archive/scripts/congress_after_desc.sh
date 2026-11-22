#!/bin/bash
# After the Qwen descriptions: merge, embed (5 GPUs), score synthetic + real, compare synthetic first stages.
cd "$(dirname "$0")/../src"; export HF_HOME=../.hf TMPDIR=${TMPDIR:-/tmp}
# (shards already finished)
../.venv/bin/python congress_desc.py merge
for s in 0 1 2 3 4; do CUDA_VISIBLE_DEVICES=$((1+s)) ../.venv/bin/python congress_desc.py embed --shard $s & done; wait
../.venv/bin/python congress_desc.py embed-merge
for t in congress_synth2 congress; do OBLIQ_TASK=$t CUDA_VISIBLE_DEVICES=1 ../.venv/bin/python congress_desc.py score; done
OBLIQ_TASK=congress_synth2 ../.venv/bin/python congress_big.py eval --firsts base hyde hydeqwen desc descsym text+desc hyde+desc
echo ALL DONE
