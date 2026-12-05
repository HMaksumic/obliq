#!/bin/bash
# POJ-104 code-clone simulation (src/codeclone.py) on MIT ORCD Engaging: embed the 12,000 test programs, check the
# vectorized loop against feedback.RobustRocchio, simulate. Small encoders first, so first results come early.
# Writes DONE or FAILED in the run folder. Submit from the login node: sbatch codeclone.sbatch
#SBATCH -J codeclone
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o /home/hamzamak/orcd/scratch/codeclone/logs/slurm-%j.out

set -uo pipefail
S=/home/hamzamak/orcd/scratch/codeclone
export HF_HOME=$S/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CODECLONE_RUNS=$S/runs CODECLONE_RESULTS=$S/results
PY=$S/env/bin/python
cd $S/src
rm -f $S/DONE $S/FAILED
echo "job $SLURM_JOB_ID on $(hostname), $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"

step() {
  echo "== $(date '+%F %T') $*"
  "$@" || { echo "== FAILED at: $*"; echo "$*" > $S/FAILED; exit 1; }
}

step $PY codeclone.py embed unixcoder codesage-small-v2 codesage-base-v2 qwen3-0.6b
step $PY codeclone.py check unixcoder
step $PY codeclone.py sim                       # first results: the four small encoders
step $PY codeclone.py embed codesage-large-v2 qwen3-8b qwen3-8b-instruct
step $PY codeclone.py sim                       # all seven encoders
echo "== $(date '+%F %T') all steps done"
date > $S/DONE
