"""Fine-tune and score a small yes/no oblique-relevance judge on Tinker (LoRA).

The prompt is the "implicit" Twitter judge prompt of qwen_rerank.py, unchanged, so base-model scores
here are comparable with the team's local Qwen3-8B screen. The judge's score is
p(yes) = sigmoid(logsumexp(logp Yes, yes) - logsumexp(logp No, no)) at the first answer token,
the same readout as qwen_rerank.Judge. Training puts cross-entropy on that one token only.

    python judge_tinker.py check                                   # key works? which models?
    python judge_tinker.py score --model Qwen/Qwen3-8B --split eval --limit 400 --tag base8b_pilot
    python judge_tinker.py train --model Qwen/Qwen3-8B --name tw8b_r32 --max-pairs 2000
    python judge_tinker.py score --model Qwen/Qwen3-8B --ckpt tw8b_r32 --split eval --tag tw8b_r32

Inputs come from judge_data.py (judge/pairs_{tune,eval}.jsonl, synthetic queries only).
Every run writes its config, loss curve and checkpoint path under judge/runs/<name>/.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

os.environ.setdefault("OBLIQ_TASK", "twitter_synth2")  # render_parts picks the Twitter prompt from this
sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen_rerank import render_parts  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
J = ROOT / "judge"
RUNS = J / "runs"
VARIANT = "implicit"


def jl(p):
    return [json.loads(l) for l in open(p)]


def service():
    import tinker
    if not os.environ.get("TINKER_API_KEY"):
        raise SystemExit("TINKER_API_KEY is not set (see the setup notes)")
    return tinker.ServiceClient()


class Prompter:
    """Chat-formatted prompt tokens for a (query, tweet) pair, and the Yes/No token ids."""

    def __init__(self, tok):
        self.tok = tok
        self.yes = [tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "yes")]
        self.no = [tok.encode(w, add_special_tokens=False)[0] for w in ("No", "no")]

    def __call__(self, query, doc):
        system, head, tmpl = render_parts(query, VARIANT)
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": head + tmpl.format(text=doc, extra="")}]
        s = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return self.tok.encode(s, add_special_tokens=False)


def datum(prompt, target, weight):
    import tinker
    toks = prompt + [target]
    w = [0.0] * (len(toks) - 1)
    w[-1] = weight
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(toks[:-1]),
        loss_fn_inputs={"target_tokens": tinker.TensorData(data=toks[1:], dtype="int64", shape=[len(toks) - 1]),
                        "weights": tinker.TensorData(data=w, dtype="float32", shape=[len(w)])})


def p_yes(topk, P):
    lp = dict(topk)
    lse = lambda ids: np.logaddexp.reduce([lp.get(i, -1e4) for i in ids])
    return float(1 / (1 + math.exp(-(lse(P.yes) - lse(P.no)))))


# ------------------------------------------------------------------------------------------- check

def check(a):
    import tinker
    service()  # fails early with a clear message if the key is missing
    caps = tinker.RestClient().get_server_capabilities().result()
    names = [m.model_name for m in caps.supported_models]
    print("Tinker key OK.", len(names), "models available:")
    for n in names:
        print("  ", n)


# ------------------------------------------------------------------------------------------- score

def score(a):
    import tinker
    from sklearn.metrics import roc_auc_score
    rows = jl(J / f"pairs_{a.split}.jsonl")
    if a.limit:  # stratified pilot: keep every kind represented
        by = defaultdict(list)
        for r in rows:
            by[r["kind"]].append(r)
        rng = random.Random(0)
        rows = [r for k in sorted(by) for r in rng.sample(by[k], min(len(by[k]), a.limit // len(by)))]
    sc = service()
    path = None
    if a.ckpt:
        path = open(RUNS / a.ckpt / "sampler_path.txt").read().strip()
        client = sc.create_sampling_client(model_path=path)
    else:
        client = sc.create_sampling_client(base_model=a.model)
    client = client.result() if hasattr(client, "result") else client
    P = Prompter(client.get_tokenizer())
    params = tinker.SamplingParams(max_tokens=1, temperature=1.0)
    prompts = [P(r["query"], r["doc"]) for r in rows]
    ntok = sum(map(len, prompts))
    print(f"scoring {len(rows)} pairs ({ntok / 1e6:.2f}M prompt tokens) with {a.ckpt or a.model}", flush=True)
    t0, out = time.time(), [None] * len(rows)
    for i in range(0, len(rows), a.inflight):
        futs = [client.sample(prompt=tinker.ModelInput.from_ints(p), num_samples=1, sampling_params=params,
                              topk_sample_logprobs=20) for p in prompts[i: i + a.inflight]]
        for j, f in enumerate(futs):
            out[i + j] = p_yes(f.result().sequences[0].topk_logprobs[0], P)
        print(f"  {min(i + a.inflight, len(rows))}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
    tag = a.tag or (a.ckpt or a.model.split("/")[-1]) + f"_{a.split}"
    with open(J / f"scores_{tag}.jsonl", "w") as f:
        for r, p in zip(rows, out):
            f.write(json.dumps({"qid": r["qid"], "doc_id": r["doc_id"], "kind": r["kind"], "label": r["label"],
                                "p_yes": p}) + "\n")
    report(tag, rows, out, model=a.model, ckpt=path)


def report(tag, rows, p, **meta):
    from sklearn.metrics import roc_auc_score
    y = np.array([r["label"] for r in rows])
    p = np.array(p)
    kinds = np.array([r["kind"] for r in rows])
    res = {"tag": tag, "n": len(rows), **meta, "auc_all": roc_auc_score(y, p)}
    for k in ("explicit", "judged", "random"):
        m = (kinds == "pos") | (kinds == k)
        if (kinds == k).any() and (kinds == "pos").any():
            res[f"auc_pos_vs_{k}"] = roc_auc_score(y[m], p[m])
    per_q = defaultdict(list)
    for r, s in zip(rows, p):
        per_q[r["qid"]].append((r["label"], s))
    qa = [roc_auc_score(*zip(*v)) for v in per_q.values() if 0 < sum(l for l, _ in v) < len(v)]
    res["auc_per_query_mean"], res["n_queries"] = float(np.mean(qa)), len(qa)
    res["mean_p_yes"] = {k: float(p[kinds == k].mean()) for k in sorted(set(kinds))}
    print(json.dumps(res, indent=1))
    with open(J / "results.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")


# ------------------------------------------------------------------------------------------- train

def train(a):
    import tinker
    from tinker_cookbook.hyperparam_utils import get_lr
    rows = jl(J / "pairs_tune.jsonl")
    if a.max_pairs and a.max_pairs < len(rows):
        rows = random.Random(a.seed).sample(rows, a.max_pairs)
    npos = sum(r["label"] for r in rows)
    nneg = len(rows) - npos
    # Class weights: positives and negatives contribute equally to the loss.
    wpos, wneg = len(rows) / (2 * npos), len(rows) / (2 * nneg)
    lr = a.lr or get_lr(a.model)
    out = RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    cfg = {**vars(a), "lr": lr, "n_pairs": len(rows), "n_pos": npos, "n_neg": nneg, "w_pos": wpos, "w_neg": wneg}
    json.dump(cfg, open(out / "config.json", "w"), indent=1)
    sc = service()
    tc = sc.create_lora_training_client(base_model=a.model, rank=a.rank, seed=a.seed)
    tc = tc.result() if hasattr(tc, "result") else tc
    P = Prompter(tc.get_tokenizer())
    data = [datum(P(r["query"], r["doc"]), P.yes[0] if r["label"] else P.no[0], wpos if r["label"] else wneg)
            for r in rows]
    ntok = sum(d.model_input.length for d in data)
    steps_per_epoch = math.ceil(len(data) / a.batch)
    total = steps_per_epoch * a.epochs
    print(f"{a.model}: {len(data)} pairs ({npos} pos), {ntok / 1e6:.2f}M tokens/epoch, {total} steps, lr {lr:.2e}",
          flush=True)
    log = open(out / "log.jsonl", "w")
    step, t0 = 0, time.time()
    for ep in range(a.epochs):
        random.Random(a.seed + ep).shuffle(data)
        for i in range(0, len(data), a.batch):
            batch = data[i: i + a.batch]
            frac = step / max(1, total)
            cur = lr * (1 - frac) if a.decay else lr  # linear decay to 0
            fb = tc.forward_backward(batch, "cross_entropy")
            op = tc.optim_step(tinker.AdamParams(learning_rate=cur))
            res = fb.result()
            op.result()
            lps = [o["logprobs"].to_numpy()[-1] for o in res.loss_fn_outputs]
            ys = [d.loss_fn_inputs["target_tokens"].data[-1] == P.yes[0] for d in batch]
            nll = -float(np.mean(lps))
            acc = float(np.mean([math.exp(l) > 0.5 for l in lps]))
            rec = {"step": step, "epoch": ep, "lr": cur, "nll": nll, "label_acc": acc, "pos_frac": float(np.mean(ys)),
                   "sec": round(time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if step % 10 == 0 or step == total - 1:
                print(f"  step {step}/{total}  nll {nll:.3f}  acc {acc:.2f}  {rec['sec']}s", flush=True)
            step += 1
    path = tc.save_weights_for_sampler(name=a.name).result().path
    (out / "sampler_path.txt").write_text(path + "\n")
    print("saved sampler weights:", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "score", "train"])
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--split", default="eval", choices=["tune", "eval"])
    ap.add_argument("--limit", type=int, default=0, help="score: stratified subsample size (0 = all)")
    ap.add_argument("--ckpt", help="score: run name under judge/runs/ to load instead of the base model")
    ap.add_argument("--tag")
    ap.add_argument("--inflight", type=int, default=64)
    ap.add_argument("--name", help="train: run name")
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--decay", action="store_true", default=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "train" and not a.name:
        ap.error("train needs --name")
    {"check": check, "score": score, "train": train}[a.cmd](a)
