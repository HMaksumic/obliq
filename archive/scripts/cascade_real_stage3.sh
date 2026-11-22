#!/bin/bash
# After the local cascade on the real queries: Sonnet aligned rerank of the stage-2 top 50 (batch), then eval.
cd "$(dirname "$0")/../src"; export OBLIQ_TASK=congress
until grep -q "CASCADE DONE" ../logs/cascade_real.log; do sleep 60; done
source ~/.bashrc >/dev/null 2>&1
../.venv/bin/python congress_big.py rerank-submit --final --first cascade --variant aligned --k 50
for i in $(seq 180); do
  ../.venv/bin/python congress_big.py rerank-collect --final --first cascade --variant aligned --k 50 > ../logs/cascade_real_collect.txt 2>&1
  grep -q "collected" ../logs/cascade_real_collect.txt && break; sleep 120
done
cat ../logs/cascade_real_collect.txt
../.venv/bin/python congress_big.py eval --final --firsts hyde cascade
echo STAGE3 DONE
