"""Index-time descriptions of the exchange in every Congress passage, written locally by Qwen3-8B
(no API), with the same prompt as the Haiku descriptions used for the extractability measurement.

    python congress_desc.py sample                      # the passages sampled by extractability.py (check S)
    python congress_desc.py run --shard i --nshards 5   # whole corpus, one GPU per shard
    python congress_desc.py merge
    python congress_desc.py embed --shard i --nshards 5 / embed-merge   # GPU
    OBLIQ_TASK=congress_synth2 python congress_desc.py score            # GPU; runs/<task>/desc*_scores.npy
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "congress"
OUT = ROOT / "congress_big" / "desc"
PROMPT = """Below is a passage from a US congressional hearing transcript. Describe the exchange in it the way someone who watched it might remember it: who is pressing whom (by role, never by name), the dynamic between them, the emotional register, the rhetorical moves (a trap, a deflection, a gotcha document, stonewalling, an admission), and anything memorable that happens. Do not use names, dates, committees or quotes. 60 to 100 words.

PASSAGE
{text}"""


def generate(docs, out_path, bs=48):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", padding_side="left")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype=torch.float16).cuda().eval()
    done = {json.loads(l)["_id"] for l in open(out_path)} if out_path.exists() else set()
    docs = sorted((d for d in docs if d["_id"] not in done), key=lambda d: len(d["text"]))  # less padding

    def run_split(prompts):
        """Generate for a batch, halving it on OOM (the longest passages come last in the length order)."""
        try:
            x = tok(prompts, return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                y = model.generate(**x, max_new_tokens=160, do_sample=False)
            return [tok.decode(ids, skip_special_tokens=True).strip() for ids in y[:, x.input_ids.shape[1]:]]
        except torch.OutOfMemoryError:
            x = y = None
        torch.cuda.empty_cache()  # outside the except, so the failed batch's tensors are freed
        h = len(prompts) // 2
        print("OOM, splitting batch of", len(prompts), flush=True)
        return run_split(prompts[:h]) + run_split(prompts[h:])
    with open(out_path, "a") as f:
        for i in range(0, len(docs), bs):
            chunk = docs[i: i + bs]
            prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(text=d["text"][:2500])}],
                                               tokenize=False, add_generation_prompt=True, enable_thinking=False)
                       for d in chunk]
            for d, out in zip(chunk, run_split(prompts)):
                f.write(json.dumps({"_id": d["_id"], "scenario": out}) + "\n")
            f.flush()
            if (i // bs) % 20 == 0:
                print(f"{i + len(chunk)}/{len(docs)}", flush=True)


def corpus():
    return [json.loads(l) for l in open(SRC / "corpus.jsonl")]


def sample(args):
    want = {json.loads(l)["_id"] for l in open(ROOT / "extractability" / "congress_scenarios.jsonl")}
    OUT.mkdir(parents=True, exist_ok=True)
    generate([d for d in corpus() if d["_id"] in want], OUT / "sample_qwen.jsonl")


def run(args):
    OUT.mkdir(parents=True, exist_ok=True)
    generate(corpus()[args.shard::args.nshards], OUT / f"qwen_s{args.shard}of{args.nshards}.jsonl")


def embed(args):
    """Embed the descriptions (sharded across GPUs); passages without one fall back to their text."""
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    D = {r["_id"]: r["scenario"] for r in map(json.loads, open(OUT / "qwen.jsonl"))}
    T = [D.get(d["_id"]) or d["text"][:2000] for d in corpus()][args.shard::args.nshards]
    m = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cuda", model_kwargs={"torch_dtype": torch.float16})
    E = m.encode(T, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    np.save(OUT / f"emb_s{args.shard}of{args.nshards}.npy", E.astype(np.float16))
    print("embedded shard", args.shard, E.shape, flush=True)


def embed_merge(args):
    import numpy as np
    n = args.nshards
    P = [np.load(OUT / f"emb_s{i}of{n}.npy") for i in range(n)]
    E = np.zeros((sum(len(p) for p in P), P[0].shape[1]), np.float16)
    for i, p in enumerate(P):
        E[i::n] = p
    np.save(OUT / "emb.npy", E)
    print("merged description embeddings", E.shape)


def score(args):
    """Post vs descriptions, for the task in OBLIQ_TASK (both are descriptions of the exchange, so the post is
    encoded with the query instruction and also without it)."""
    import os

    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    task = os.environ["OBLIQ_TASK"]
    Q = [json.loads(l)["text"] for l in open(ROOT / "data" / task / "queries.jsonl")]
    D = np.load(OUT / "emb.npy").astype(np.float32)
    m = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cuda", model_kwargs={"torch_dtype": torch.float16})
    for name, kw in (("desc", {"prompt_name": "query"}), ("desc_sym", {})):
        E = m.encode(Q, normalize_embeddings=True, **kw)
        np.save(ROOT / "runs" / task / f"{name}_scores.npy", (E @ D.T).astype(np.float32))
    print("saved description scores for", task)


def merge(args):
    rows = {}
    for f in sorted(OUT.glob("qwen_s*of*.jsonl")):
        for r in map(json.loads, open(f)):
            rows[r["_id"]] = r["scenario"]
    with open(OUT / "qwen.jsonl", "w") as f:
        f.writelines(json.dumps({"_id": k, "scenario": v}) + "\n" for k, v in rows.items())
    print(len(rows), "descriptions")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "run", "merge", "embed", "embed-merge", "score"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=5)
    a = ap.parse_args()
    {"sample": sample, "run": run, "merge": merge, "embed": embed, "embed-merge": embed_merge, "score": score}[a.cmd](a)
