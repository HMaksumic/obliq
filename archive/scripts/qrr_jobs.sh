cd "$(dirname "$0")/../src"; export HF_HOME=../.hf; H=../.venv-vllm/bin/python
GPUS=(1 4 5); N=3
log() { echo "$(date +%T) $*" >> ../logs/qrr_jobs.out; }
job() { # job TASK VARIANT
  for s in 0 1 2; do OBLIQ_TASK=$1 CUDA_VISIBLE_DEVICES=${GPUS[$s]} $H qwen_rerank.py run --variant $2 --shard $s --nshards $N > ../logs/qrr_$1_$2_$s.log 2>&1 & done; wait; log $1 $2 done; }
job twitter_synth gloss; job twitter_synth plain; job math_synth plain; job math_synth sketch
until grep -q "queries; positives" ../logs/synth2.log 2>/dev/null; do sleep 30; done
job twitter_synth2 gloss; job twitter_synth2 plain
log ALL DONE
