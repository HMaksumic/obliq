#!/bin/bash
# Put the committed synthetic tuning sets (synthetic/<name>/) where the code expects them (data/<name>/),
# reusing the real task's corpus. Run after get_data.sh. Writing-Style sets use an external corpus:
# regenerate them with synth_writing.py instead.
set -euo pipefail
cd "$(dirname "$0")/.."
for d in synthetic/*/; do
  n=$(basename $d); real=${n%%_synth*}
  [ "$real" = writing ] && continue
  mkdir -p data/$n; cp $d/* data/$n/
  ln -sf "$PWD/data/$real/corpus.jsonl" data/$n/corpus.jsonl
  echo "data/$n"
done
