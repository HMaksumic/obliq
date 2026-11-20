"""Small-model reranker: Qwen3-8B answers yes/no for each of a query's top-K first-stage candidates.

The query sits in a cached prefix; candidates are batched suffixes; score = p(Yes). Candidates may
carry index-time extras (a tweet's Haiku stance description, a problem's Sonnet sketch); the query
side only ever has its own text, so nothing big runs at query time.

    OBLIQ_TASK=twitter_synth2 python qwen_rerank.py run --variant gloss --shard 0 --nshards 4
    OBLIQ_TASK=twitter_synth2 python qwen_rerank.py eval
Real query sets (math, twitter) are refused unless --final is given: they are test-only.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from common import TASK, load, query_problem, rank
from score import probe_scores, rrf, run_of

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "rerank"
K = int(os.environ.get("QRR_K", 100))
FIRST = os.environ.get("QRR_FIRST", "gloss")  # Twitter first stage: gloss (no API) or hyde
IS_MATH = TASK.startswith("math")

TW_SYSTEM = ("You judge a search over tweets about the 2025-26 military conflict involving Iran, Israel and the "
             "United States. The search request describes a stance the wanted tweets take, often implicitly "
             "(sarcasm, irony, insinuation), and paraphrases names and places: for example \"the Levantine ally\" "
             "is Israel, \"the American head of state\" is the US president, \"the Persian Gulf nation\" is Iran.")
TW_IMPLICIT = (" The wanted tweets express the stance implicitly; tweets that state it outright, and news reports "
               "on the topic, are not wanted even when they agree with it.")
MATH_SYSTEM = ("You judge a search over competition math problems. Two problems match when their solutions turn on "
               "the same key insight or plan of attack, even if they come from different areas of mathematics and "
               "look nothing alike on the surface.")


def first_stage(depth=1000):
    corpus, queries, ex = load()
    ids = [d["_id"] for d in corpus]
    runs = ROOT / "runs" / ("" if TASK == "math" else TASK)
    dense = np.load(runs / "qwen3-0.6b_scores.npy")
    if IS_MATH:
        qtag = "q_qwen3-8b_nosketch" if TASK == "math" else "q_synth_nosketch"
        A = lambda t: np.load(ROOT / "annotations" / f"{t}.npy")
        S = rrf(probe_scores(A("qwen3-8b_nosketch"), A(qtag), "cos"), dense)
    elif FIRST == "hyde":  # + Sonnet example tweets (query-time API)
        S = rrf(np.load(runs / "gloss_scores.npy"), dense, np.load(runs / "hyde_sonnet_scores.npy"))
    else:
        S = rrf(np.load(runs / "gloss_scores.npy"), dense)
    return {q["_id"]: rank(S[i], ids, ex.get(q["_id"], []), k=depth) for i, q in enumerate(queries)}


def extras(variant):
    if variant == "gloss":
        p = ROOT / "taxonomy_twitter" / "glosses.jsonl"
        return {r["_id"]: r["gloss"] for r in map(json.loads, open(p))}
    if variant == "sketch":
        return {r["_id"]: r["sketch"] for r in map(json.loads, open(ROOT / "sketches" / "sketches.jsonl"))}
    return {}


def render_parts(query, variant):
    """(system, user text before the candidate, template for the candidate part)."""
    if IS_MATH:
        head = f"QUERY PROBLEM\n{query_problem(query)[:3000]}\n\nCANDIDATE PROBLEM\n"
        cand = "{text}" + ("\n\nSOLUTION SKETCH OF THE CANDIDATE (model-written, may contain mistakes)\n{extra}"
                           if variant == "sketch" else "")
        q = "\n\nWould the query problem's solution turn on the same key insight as the candidate's? Answer Yes or No."
        return MATH_SYSTEM, head, cand + q
    head = f"SEARCH REQUEST\n{query}\n\nTWEET\n"
    cand = "{text}" + ("\n\nSTANCE OF THE TWEET (model-written summary)\n{extra}" if variant == "gloss" else "")
    if variant == "implicit":  # OBLIQ gold is implicit tweets only; outright statements are distractors
        q = ("\n\nDoes this tweet take the stance described in the search request implicitly (through sarcasm, "
             "irony, insinuation, framing or a rhetorical question)? Answer No if it states the stance outright "
             "or is a news report. Answer Yes or No.")
        return TW_SYSTEM + TW_IMPLICIT, head, cand + q
    q = "\n\nDoes this tweet take the stance described in the search request? Answer Yes or No."
    return TW_SYSTEM, head, cand + q


class Judge:
    def __init__(self, model="Qwen/Qwen3-8B", kv_tokens=40_000):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(
            model, torch_dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
        self.yes = [self.tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "yes")]
        self.no = [self.tok.encode(w, add_special_tokens=False)[0] for w in ("No", "no")]
        self.kv_tokens = kv_tokens

    def __call__(self, system, head, cand_texts, raw_post=None):
        """raw_post given: head and raw_post are the literal prompt text before and after each candidate
        (for models with a fixed prompt format, such as Qwen3-Reranker)."""
        torch = self.torch
        from transformers import DynamicCache
        if raw_post is not None:
            pre, post = head, raw_post
        else:
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": head + "\x00"}]
            full = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            pre, post = full.split("\x00")
        pids = torch.tensor([self.tok.encode(pre, add_special_tokens=False)], device="cuda")
        with torch.inference_mode():
            legacy = self.model.model(input_ids=pids, use_cache=True).past_key_values.to_legacy_cache()
            sfx = [self.tok.encode(c + post, add_special_tokens=False)[:1500] for c in cand_texts]
            order = np.argsort([len(s) for s in sfx])  # similar lengths per batch, less padding
            out = np.zeros(len(sfx), np.float32)
            i = 0
            while i < len(order):
                L = len(sfx[order[min(i + 63, len(order) - 1)]])
                B = max(1, min(64, self.kv_tokens // (pids.shape[1] + L)))
                idx = order[i: i + B]
                L = max(len(sfx[j]) for j in idx)
                x = torch.tensor([sfx[j] + [0] * (L - len(sfx[j])) for j in idx], device="cuda")
                lens = torch.tensor([len(sfx[j]) for j in idx], device="cuda")
                cache = DynamicCache.from_legacy_cache(
                    tuple((k.expand(len(idx), -1, -1, -1), v.expand(len(idx), -1, -1, -1)) for k, v in legacy))
                h = self.model.model(input_ids=x, past_key_values=cache, use_cache=True).last_hidden_state
                h = h[torch.arange(len(idx), device="cuda"), lens - 1]
                z = (h @ self.model.lm_head.weight[self.yes + self.no].T).float()
                p = torch.sigmoid(torch.logsumexp(z[:, :2], -1) - torch.logsumexp(z[:, 2:], -1))
                out[idx] = p.cpu().numpy()
                i += len(idx)
        return out


def path(variant, shard=None, nshards=None):
    base = f"qwen_{TASK}_{variant}_k{K}" + ("" if FIRST == "gloss" else f"_{FIRST}")
    return OUT / (f"{base}_s{shard}of{nshards}.json" if shard is not None else f"{base}.json")


def run(args):
    corpus, queries, _ = load()
    text = {d["_id"]: " ".join(d["text"].split())[:2500] for d in corpus}
    ex = extras(args.variant)
    base = first_stage()
    judge = Judge()
    res, t0 = {}, time.time()
    mine = queries[args.shard::args.nshards]
    for n, q in enumerate(mine):
        system, head, tmpl = render_parts(q["text"], args.variant)
        cands = base[q["_id"]][:K]
        p = judge(system, head, [tmpl.format(text=text[d], extra=ex.get(d, "")) for d in cands])
        res[q["_id"]] = dict(zip(cands, map(float, p)))
        if (n + 1) % 10 == 0:
            print(f"{n + 1}/{len(mine)} queries, {(time.time() - t0) / (n + 1):.1f} s/query", flush=True)
    json.dump(res, open(path(args.variant, args.shard, args.nshards), "w"))


def merged(variant):
    res = {}
    for f in OUT.glob(path(variant).stem + "_s*of*.json"):
        res.update(json.load(open(f)))
    return res


def eval_(args):
    import synth_eval as se
    from common import evaluate
    base = first_stage()
    print(f"{'system':40s} | nDCG@10  R@100 | seed MRR  R@10  R@100   ({TASK}, n={len(base)})")

    def show(name, run):
        e = evaluate(run)
        m, a, b = se.seed_metrics(run)
        print(f"{name:40s} | {e['ndcg@10']:7.3f} {e['recall@100']:6.3f} | {m:8.3f} {a:5.3f} {b:6.3f}")

    show("first stage", base)
    for v in args.variants:
        P = merged(v)
        if len(P) < len(base):
            print(f"{v}: only {len(P)} of {len(base)} queries scored")
            continue
        by_p = {q: sorted(r[:K], key=lambda d: -P[q][d]) + r[K:] for q, r in base.items()}
        fused = {}
        for q, r in base.items():
            pr = {d: i for i, d in enumerate(sorted(r[:K], key=lambda d: -P[q][d]))}
            fused[q] = sorted(r[:K], key=lambda d: -(1 / (60 + pr[d]) + 1 / (60 + r.index(d)))) + r[K:]
        show(f"Qwen rerank top {K} ({v}), by p(yes)", by_p)
        show(f"Qwen rerank top {K} ({v}), RRF with first", fused)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "eval"])
    ap.add_argument("--variant", default="plain", choices=["plain", "gloss", "sketch", "implicit"])
    ap.add_argument("--variants", nargs="+", default=["plain", "gloss", "sketch"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--final", action="store_true", help="allow the real (test-only) query sets")
    a = ap.parse_args()
    if TASK in ("math", "twitter") and not a.final:
        raise SystemExit(f"{TASK} holds the real queries, which are test-only; pass --final for the frozen run")
    {"run": run, "eval": eval_}[a.cmd](a)
