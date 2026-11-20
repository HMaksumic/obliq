"""Synthetic Congress tip-of-the-tongue queries written by a different model family (Qwen3-8B, local), so that
Sonnet query rewrites are not inverting Sonnet's own phrasing (the self-inversion seen on congress_synth2).

Same pipeline as synth_congress.py: the benchmark's generation prompt (App. D.5.1) with a random opening
style, keep memorability >= 3, then the same hardening pass. Seeds are new passages (none used by
congress_synth). Writes data/congress_synthq.

    CUDA_VISIBLE_DEVICES=3 python synth_congress_qwen.py --n 450
"""
import argparse
import json
import random
import re
from pathlib import Path

from synth_congress import HARDEN, SRC, STYLES, SYSTEM

ROOT = Path(__file__).resolve().parent.parent
DST = ROOT / "data" / "congress_synthq"
FORMAT = '\n\nReturn ONLY a JSON object: {"memorability": <1-5>, "post": "<the post, or an empty string if memorability < 3>"}'


def generate(tok, model, chats, max_new, bs=12):
    import torch
    order = sorted(range(len(chats)), key=lambda i: len(str(chats[i])))
    out = [None] * len(chats)
    for s in range(0, len(order), bs):
        idx = order[s: s + bs]
        prompts = [tok.apply_chat_template(chats[i], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for i in idx]
        x = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            y = model.generate(**x, max_new_tokens=max_new, do_sample=True, temperature=0.7, top_p=0.9)
        for i, ids in zip(idx, y[:, x.input_ids.shape[1]:]):
            out[i] = tok.decode(ids, skip_special_tokens=True).strip()
        print(f"{min(s + bs, len(order))}/{len(order)}", flush=True)
    return out


def parse(t):
    m = re.search(r"\{.*\}", t, re.S)
    try:
        r = json.loads(m.group(0))
        return int(r["memorability"]), str(r.get("post", "")).strip()
    except Exception:
        return None, ""


def main(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(args.seed)
    C = [json.loads(l) for l in open(SRC / "corpus.jsonl")]
    used = {json.loads(l)["seed"] for l in open(ROOT / "data" / "congress_synth" / "meta.jsonl")}
    if args.append:
        used |= {json.loads(l)["seed"] for l in open(DST / "meta.jsonl")}
    rng = random.Random(args.seed)
    seeds = [d for d in rng.sample(C, args.n * 2) if d["_id"] not in used][: args.n]
    styles = [rng.choice(STYLES) for _ in seeds]
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", padding_side="left")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", torch_dtype=torch.float16).cuda().eval()

    chats = [[{"role": "system", "content": SYSTEM.format(style=st)},
              {"role": "user", "content": "PASSAGE: " + d["text"][:4000] + FORMAT}] for d, st in zip(seeds, styles)]
    raw = generate(tok, model, chats, 700)
    rows = []
    for d, st, t in zip(seeds, styles, raw):
        mem, post = parse(t)
        rows.append({"seed": d["_id"], "style": st, "memorability": mem, "post": post})
    keep = [r for r in rows if r["memorability"] and r["memorability"] >= 3 and len(r["post"].split()) > 40]
    print(f"parsed {sum(r['memorability'] is not None for r in rows)}/{len(rows)}; kept {len(keep)}", flush=True)

    hard = generate(tok, model, [[{"role": "user", "content": HARDEN.format(post=r["post"])}] for r in keep], 400)
    DST.mkdir(exist_ok=True)
    if not (DST / "corpus.jsonl").exists():
        (DST / "corpus.jsonl").symlink_to(SRC / "corpus.jsonl")
    mode = "a" if args.append else "w"
    start = sum(1 for _ in open(DST / "queries.jsonl")) if args.append else 0
    with open(DST / "meta.jsonl", mode) as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    with open(DST / "queries.jsonl", mode) as fq, open(DST / "qrels.tsv", mode) as fr, open(DST / "unhardened.jsonl", mode) as fu:
        if not args.append:
            fr.write("query-id\tcorpus-id\tscore\n")
        for k, (r, h) in enumerate(zip(keep, hard), start):
            qid = f"q{k:04d}"
            h = h if len(h.split()) > 30 else r["post"]
            fq.write(json.dumps({"_id": qid, "text": h}) + "\n")
            fu.write(json.dumps({"_id": qid, "text": r["post"]}) + "\n")
            fr.write(f"{qid}\t{r['seed']}\t1\n")
    print("wrote", len(keep), "queries to", DST)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=450)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--append", action="store_true", help="add queries from new seeds to data/congress_synthq")
    main(ap.parse_args())
