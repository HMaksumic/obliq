#!/bin/bash
# Download the OBLIQ-Bench Math Meta-Program task into data/math.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/math
BASE=https://huggingface.co/datasets/dianetc/OBLIQ-Bench/resolve/main/analogues/math
for f in corpus/corpus.jsonl queries+qrels/queries.jsonl queries+qrels/qrels.tsv \
         queries+qrels/qrels_pool.tsv queries+qrels/per_query_excluded_ids.json; do
  curl -sSfL "$BASE/$f" -o "data/math/$(basename "$f")"
done
ls -l data/math
