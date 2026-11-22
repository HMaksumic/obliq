"""Query sketches from Qwen3-8B (no API at query time), same prompt as make_sketches.py.

    python qwen_sketch.py [--think]   # -> sketches/query_sketches_qwen[_think].jsonl
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import TASK, query_docs
from make_sketches import PROMPT

ROOT = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("--think", action="store_true")
args = ap.parse_args()
tag = ("" if TASK == "math" else f"_{TASK}") + ("_think" if args.think else "")
out = ROOT / "sketches" / f"query_sketches_qwen{tag}.jsonl"
out.unlink(missing_ok=True)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", padding_side="left")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype=torch.float16).cuda().eval()
docs = query_docs()
bs = 8 if args.think else 16
for s in range(0, len(docs), bs):
    chunk = docs[s: s + bs]
    prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(problem=d["text"].strip())}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=args.think)
               for d in chunk]
    x = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    with torch.inference_mode():
        y = model.generate(**x, max_new_tokens=6000 if args.think else 600, do_sample=False)
    with open(out, "a") as f:
        for d, ids in zip(chunk, y[:, x.input_ids.shape[1]:]):
            text = tok.decode(ids, skip_special_tokens=True)
            text = text.split("</think>")[-1].strip()
            f.write(json.dumps({"_id": d["_id"], "sketch": text}) + "\n")
    print(f"{s + len(chunk)}/{len(docs)}", flush=True)
