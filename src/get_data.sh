#!/bin/bash
# Download OBLIQ-Bench Writing-Style (analogues/writing) into data/writing/.
# The Writing-Style synthetic sets use an external corpus: build them with synth_writing.py (and --v2).
# The other tasks' downloader is archive/src/get_data.sh.
set -uo pipefail
cd "$(dirname "$0")/.."
B=https://huggingface.co/datasets/dianetc/OBLIQ-Bench/resolve/main/analogues/writing
mkdir -p data/writing
for f in corpus/corpus.jsonl queries+qrels/queries.jsonl queries+qrels/qrels.tsv \
         queries+qrels/per_query_excluded_ids.json; do
  curl -sSfL "$B/$f" -o "data/writing/$(basename "$f")" 2>/dev/null || rm -f "data/writing/$(basename "$f")"
done
ls -l data/writing
