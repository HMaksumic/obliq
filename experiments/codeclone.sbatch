#!/bin/bash
# POJ-104 code-clone simulation (experiments/codeclone.py) on a Slurm GPU node: embed the 12,000 test programs,
# check the vectorized loop against feedback.RobustRocchio, simulate. Small encoders first, so first results come early.
# Writes DONE or FAILED in $CODECLONE_DIR. Submit from the repo root, with CODECLONE_DIR set to a scratch folder that
# holds a Python env (env/) and a pre-filled Hugging Face cache (hf/; the job runs offline):
#   CODECLONE_DIR=/path/to/scratch/codeclone sbatch experiments/codeclone.sbatch
# Partition and GPU type below are cluster-specific; adjust them for yours.
#SBATCH -J codeclone
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o slurm-codeclone-%j.out

set -uo pipefail
S=${CODECLONE_DIR:?set CODECLONE_DIR to a scratch folder holding env/ and hf/}
export HF_HOME=$S/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CODECLONE_RUNS=$S/runs CODECLONE_RESULTS=$S/results
PY=${PY:-$S/env/bin/python}
cd "${SLURM_SUBMIT_DIR:-.}"
rm -f "$S/DONE" "$S/FAILED"
echo "job $SLURM_JOB_ID on $(hostname), $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"

step() {
  echo "== $(date '+%F %T') $*"
  "$@" || { echo "== FAILED at: $*"; echo "$*" > "$S/FAILED"; exit 1; }
}

step "$PY" experiments/codeclone.py embed unixcoder codesage-small-v2 codesage-base-v2 qwen3-0.6b
step "$PY" experiments/codeclone.py check unixcoder
step "$PY" experiments/codeclone.py sim                       # first results: the four small encoders
step "$PY" experiments/codeclone.py embed codesage-large-v2 qwen3-8b qwen3-8b-instruct
step "$PY" experiments/codeclone.py sim                       # all seven encoders
echo "== $(date '+%F %T') all steps done"
date > "$S/DONE"
