"""Put Twitter queries in tweet form: Sonnet writes example tweets for each stance description
(names spelled out), which are then embedded and classified exactly like corpus tweets.

    python tw_hyde.py generate                       # Sonnet, all 281 queries
    python tw_hyde.py embed                          # dense: mean of example-tweet embeddings
    python tw_hyde.py classify                       # Qwen stance labels, mean over examples
"""
import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OBLIQ_TASK", "twitter")
import numpy as np

from common import TASK, load

ROOT = Path(__file__).resolve().parent.parent
QSUF = "" if TASK == "twitter" else f"_{TASK}"
PATH = ROOT / "taxonomy_twitter" / f"hyde{QSUF}.jsonl"
N = 5

PROMPT = """Below is a description of tweets someone is searching for, from a collection of tweets about the 2025-26 military conflict involving Iran, Israel and the United States. The description deliberately paraphrases names and places (for example "the Levantine ally" means Israel, "the 45th White House occupant" means Trump, "the Persian Gulf nation" means Iran).

Write {n} different, realistic tweets that a matching search would find. Make them read like real tweets from this conflict: varied lengths and tones, plain names (Trump, Netanyahu, Iran, Khamenei, Hormuz and so on), hashtags or @-replies where natural, and the stance expressed implicitly where the description says so (sarcasm, insinuation, a rhetorical question) rather than spelled out.

DESCRIPTION
{query}"""

SCHEMA = {"type": "object", "properties": {"tweets": {"type": "array", "items": {"type": "string"}}},
          "required": ["tweets"], "additionalProperties": False}


def hyde(source="sonnet"):
    p = PATH if source == "sonnet" else PATH.with_name(f"hyde_{source}{QSUF}.jsonl")
    return {r["qid"]: r["tweets"] for r in map(json.loads, open(p))}


def generate_local(args):
    """Same prompt on Qwen3-8B (no API): numbered lines instead of JSON."""
    import re

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    queries = load()[1]
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", padding_side="left")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype=torch.float16).cuda().eval()
    note = "\n\nReply with exactly {n} lines, each starting with its number, like 1. <tweet>".format(n=N)
    out = PATH.with_name(f"hyde_qwen{QSUF}.jsonl")
    out.unlink(missing_ok=True)
    torch.manual_seed(0)
    for s in range(0, len(queries), 16):
        qs = queries[s: s + 16]
        prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(n=N, query=q["text"]) + note}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for q in qs]
        x = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            y = model.generate(**x, max_new_tokens=700, do_sample=True, temperature=0.8, top_p=0.95)
        with open(out, "a") as f:
            for q, ids in zip(qs, y[:, x.input_ids.shape[1]:]):
                text = tok.decode(ids, skip_special_tokens=True)
                tw = [m.strip() for m in re.findall(r"^\s*\d+[.)]\s*(.+)$", text, flags=re.M)][:N] or [text.strip()]
                f.write(json.dumps({"qid": q["_id"], "tweets": tw}) + "\n")
        print(f"{s + len(qs)}/{len(queries)}", flush=True)


def generate(args):
    import anthropic
    queries = load()[1]
    done = hyde() if PATH.exists() else {}
    todo = [q for q in queries if q["_id"] not in done]
    client, lock, tot = anthropic.Anthropic(max_retries=8), threading.Lock(), [0, 0]

    def one(q):
        m = client.messages.create(
            model="claude-sonnet-5-5", max_tokens=4000,
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": PROMPT.format(n=N, query=q["text"])}])
        tw = json.loads(next(b.text for b in m.content if b.type == "text"))["tweets"]
        with lock:
            tot[0] += m.usage.input_tokens
            tot[1] += m.usage.output_tokens
            with open(PATH, "a") as f:
                f.write(json.dumps({"qid": q["_id"], "tweets": tw}) + "\n")

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, todo))
    print(f"{len(todo)} queries; {tot[0]:,} in / {tot[1]:,} out (~${tot[0] * 2e-6 + tot[1] * 10e-6:.2f})")
    if len(hyde()) < len(queries):
        print(f"WARNING: only {len(hyde())} of {len(queries)} queries have example tweets")


def embed(args):
    import torch
    from sentence_transformers import SentenceTransformer
    queries, H = load()[1], hyde(args.source)
    model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cuda",
                                model_kwargs={"torch_dtype": torch.float16})
    D = np.load(ROOT / "runs" / "twitter" / "qwen3_doc_emb.npy")
    # Example tweets are documents, so they are encoded like documents (no query instruction).
    # A query with no example tweets (missing or refused) falls back to its own text.
    E = np.stack([model.encode(H.get(q["_id"]) or [q["text"]], normalize_embeddings=True).mean(0) for q in queries])
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    np.save(ROOT / "runs" / TASK / f"hyde_{args.source}_scores.npy", (E @ D.T).astype(np.float32))


def classify(args):
    from tw_taxonomy import DOC_TASK, OUT, Classifier
    queries, H = load()[1], hyde(args.source)
    clf = Classifier()
    M = np.stack([clf(H[q["_id"]], DOC_TASK).mean(0) if q["_id"] in H else np.zeros(len(clf.rows), np.float32)
                  for q in queries])
    np.save(OUT / f"labels_queries_hyde_{args.source}{QSUF}.npy", M)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["generate", "generate_local", "embed", "classify"])
    ap.add_argument("--source", default="qwen", choices=["sonnet", "qwen"])
    a = ap.parse_args()
    {"generate": generate, "generate_local": generate_local, "embed": embed, "classify": classify}[a.cmd](a)
