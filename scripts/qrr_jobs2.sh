cd "$(dirname "$0")/../src"; export HF_HOME=../.hf; H=../.venv-vllm/bin/python; V=../.venv/bin/python
GPUS=(1 4 5); N=3
log() { echo "$(date +%T) $*" >> ../logs/qrr_jobs.out; }
job() { for s in 0 1 2; do OBLIQ_TASK=$1 CUDA_VISIBLE_DEVICES=${GPUS[$s]} $H qwen_rerank.py run --variant $2 --shard $s --nshards $N > ../logs/qrr_$1_$2_$s.log 2>&1 & done; wait; log $1 $2 done; }
while pgrep -f "qwen_rerank.py run --variant gloss" > /dev/null; do sleep 15; done; log twitter_synth gloss done
job twitter_synth plain; job math_synth plain; job math_synth sketch
until grep -q "queries; positives" ../logs/synth2.log 2>/dev/null; do sleep 30; done
OBLIQ_TASK=twitter_synth2 CUDA_VISIBLE_DEVICES=1 $V baselines.py > ../logs/s2_base.log 2>&1; log synth2 baselines $?
OBLIQ_TASK=twitter_synth2 CUDA_VISIBLE_DEVICES=1 $V tw_gloss.py embed > ../logs/s2_gloss.log 2>&1; log synth2 gloss $?
job twitter_synth2 gloss; job twitter_synth2 plain
log ALL DONE
