#!/bin/bash
# Download the four OBLIQ-Bench tasks used here into data/{math,writing,twitter,congress}.
# Files a task does not ship (e.g. qrels_pool.tsv for Congress) are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
B=https://huggingface.co/datasets/dianetc/OBLIQ-Bench/resolve/main
for t in analogues/math analogues/writing descriptive/twitter tip-of-tongue/congress; do
  n=$(basename $t); mkdir -p data/$n
  for f in corpus/corpus.jsonl queries+qrels/queries.jsonl queries+qrels/qrels.tsv \
           queries+qrels/qrels_pool.tsv queries+qrels/per_query_excluded_ids.json; do
    curl -sSfL "$B/$t/$f" -o "data/$n/$(basename "$f")" 2>/dev/null || rm -f "data/$n/$(basename "$f")"
  done
  ls -l data/$n
done
