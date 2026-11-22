cd "$(dirname "$0")/../src"; export HF_HOME=../.hf
V=../.venv/bin/python; H=../.venv-vllm/bin/python
log() { echo "$(date +%T) $*" >> ../logs/synth_jobs.out; }
# GPU1: Math synthetic baselines + problem-only probe and taxonomy query annotations
( export OBLIQ_TASK=math_synth CUDA_VISIBLE_DEVICES=1
  $V baselines.py > ../logs/s_math_base.log 2>&1; log math baselines $?
  $H annotate_hf.py --queries --no-sketch --tag q_synth_nosketch --shard 0 --nshards 1 > ../logs/s_math_probe.log 2>&1; log math probes $?
  $H annotate_hf.py --queries --no-sketch --bank bank_taxonomy.json --tag q_synth_tax_nosk --shard 0 --nshards 1 > ../logs/s_math_taxnosk.log 2>&1; log math tax nosk $? ) &
# GPU4: Math synthetic Qwen sketches -> taxonomy + probe annotations with them
( export OBLIQ_TASK=math_synth CUDA_VISIBLE_DEVICES=4
  $H qwen_sketch.py > ../logs/s_math_qsk.log 2>&1; log math qwen sketches $?
  $H annotate_hf.py --queries --bank bank_taxonomy.json --query-sketches query_sketches_qwen_math_synth.jsonl --tag q_synth_tax_qsk --shard 0 --nshards 1 > ../logs/s_math_taxqsk.log 2>&1; log math tax qsk $?
  $H annotate_hf.py --queries --query-sketches query_sketches_qwen_math_synth.jsonl --tag q_synth_sketch_qsk --shard 0 --nshards 1 > ../logs/s_math_probeqsk.log 2>&1; log math probes qsk $? ) &
# GPU3: Twitter synthetic baselines + stance labels for the synthetic queries
( export OBLIQ_TASK=twitter_synth CUDA_VISIBLE_DEVICES=3
  $V baselines.py > ../logs/s_tw_base.log 2>&1; log tw baselines $?
  $H tw_taxonomy.py classify --queries > ../logs/s_tw_cls.log 2>&1; log tw stance labels $? ) &
# GPU5: gloss embeddings (corpus once) + synthetic query scores
( export OBLIQ_TASK=twitter_synth CUDA_VISIBLE_DEVICES=5
  $V tw_gloss.py embed > ../logs/s_tw_gloss.log 2>&1; log tw gloss embed $? ) &
wait; log ALL DONE
