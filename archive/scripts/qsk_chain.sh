set -eo pipefail
cd "$(dirname "$0")/../src"; export HF_HOME=../.hf
run() { # run GPU SUFFIX [--think]
  CUDA_VISIBLE_DEVICES=$1 ../.venv-vllm/bin/python qwen_sketch.py $3 > ../logs/qsk$2.log 2>&1
  CUDA_VISIBLE_DEVICES=$1 ../.venv-vllm/bin/python annotate_hf.py --queries --bank bank_taxonomy.json \
    --query-sketches query_sketches_qwen$2.jsonl --tag q_qwen3-8b_tax_qsk$2 --shard 0 --nshards 1 >> ../logs/qsk$2.log 2>&1
  cp ../annotations/q_qwen3-8b_tax_qsk$2_s0of1.npy ../annotations/q_qwen3-8b_tax_qsk$2.npy
}
run 1 "" & run 2 _think --think & wait
echo SKETCHES DONE
