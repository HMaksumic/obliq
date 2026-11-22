"""Checklist item 3, transformers version (vLLM's prefix-caching kernel fails on V100).

Manual prefix caching: one forward pass over the shared document prefix, then that KV cache
is reused for every batch of probe suffixes. Probe suffixes are identical across documents,
so they are tokenized once. p(yes) = sigmoid(logit_Yes - logit_No) at each row's last token.

    python annotate_hf.py --check                     # cached vs. uncached agreement
    python annotate_hf.py --shard 0 --nshards 5 [--limit 20] [--no-sketch]
    python annotate.py --merge --nshards 5 --tag ...  # merge shards (shared with annotate.py)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from annotate import SYSTEM, doc_text

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "math"
SPLIT = "\n\nQuestion:"


class Annotator:
    def __init__(self, model, probes, batch, kv_tokens=50_000):
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(
            model, torch_dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
        self.batch = batch
        # Appending suffixes copies the expanded prefix cache once per row, so cap
        # batch * (prefix + suffix) tokens. Qwen3-8B fp16 holds ~147 KB of KV per token.
        self.kv_tokens = kv_tokens
        self.yes = [self._first_id(w) for w in ("Yes", "yes")]
        self.no = [self._first_id(w) for w in ("No", "no")]
        # Render one full prompt to find the template text that follows the probe.
        full = self.render("DOC", "PROBE")
        tail = full[full.index("PROBE") + len("PROBE"):]
        ids = [self.tok.encode(" " + p + tail, add_special_tokens=False) for p in probes]
        self.lens = torch.tensor([len(x) for x in ids], device="cuda")
        L = int(self.lens.max())
        pad = self.tok.pad_token_id or 0
        self.suffix = torch.tensor([x + [pad] * (L - len(x)) for x in ids], device="cuda")

    def _first_id(self, w):
        return self.tok.encode(w, add_special_tokens=False)[0]

    def render(self, doc, probe):
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"{doc}{SPLIT} {probe}"}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)

    def _p_yes(self, logits):
        lse = lambda ids: torch.logsumexp(logits[:, ids].float(), dim=-1)
        return torch.sigmoid(lse(self.yes) - lse(self.no))

    def _p_yes_hidden(self, hidden):
        # Only the Yes/No rows of the output head are needed; projecting onto the full
        # 152k vocab for every suffix position is what ran out of memory on long docs.
        z = (hidden @ self.model.lm_head.weight[self.yes + self.no].T).float()
        ny = len(self.yes)
        return torch.sigmoid(torch.logsumexp(z[:, :ny], -1) - torch.logsumexp(z[:, ny:], -1))

    @torch.inference_mode()
    def __call__(self, doc):
        """Returns (p_yes over all probes, prefix length in tokens). Halves the KV budget on OOM."""
        while True:
            try:
                return self._annotate(doc)
            except torch.OutOfMemoryError:
                if self.kv_tokens < 2_000:
                    raise
                torch.cuda.empty_cache()
                self.kv_tokens //= 2
                print(f"OOM: kv_tokens -> {self.kv_tokens}", flush=True)

    def _annotate(self, doc):
        full = self.render(doc, "PROBE")
        prefix = full[: full.index(SPLIT + " PROBE") + len(SPLIT)]
        pids = torch.tensor([self.tok.encode(prefix, add_special_tokens=False)], device="cuda")
        # The base model (no LM head) gives the prefix KV cache without prefix logits.
        legacy = self.model.model(input_ids=pids, use_cache=True).past_key_values.to_legacy_cache()
        out = []
        bs = max(1, min(self.batch, self.kv_tokens // (pids.shape[1] + self.suffix.shape[1])))
        for s in range(0, len(self.suffix), bs):
            sfx, lens = self.suffix[s: s + bs], self.lens[s: s + bs]
            B = len(sfx)
            # Right padding: real tokens never attend to pads under the causal mask.
            cache = DynamicCache.from_legacy_cache(
                tuple((k.expand(B, -1, -1, -1), v.expand(B, -1, -1, -1)) for k, v in legacy))
            h = self.model.model(input_ids=sfx, past_key_values=cache, use_cache=True).last_hidden_state
            out.append(self._p_yes_hidden(h[torch.arange(B, device="cuda"), lens - 1]))
        return torch.cat(out).cpu().numpy(), pids.shape[1]

    @torch.inference_mode()
    def uncached(self, doc, probe):
        ids = torch.tensor([self.tok.encode(self.render(doc, probe), add_special_tokens=False)],
                           device="cuda")
        return float(self._p_yes(self.model(input_ids=ids).logits[:, -1]))


def load_docs(args):
    if args.queries:
        from common import query_docs
        corpus, sk_file = query_docs(), args.query_sketches
    else:
        corpus = [json.loads(l) for l in open(DATA / "corpus.jsonl")]
        sk_file = "sketches.jsonl"
    sketches = {}
    if not args.no_sketch:
        for l in open(ROOT / "sketches" / sk_file):
            r = json.loads(l)
            sketches[r["_id"]] = r["sketch"]
    return corpus, sketches


def main(args):
    probes = json.load(open(ROOT / "probes" / args.bank))
    corpus, sketches = load_docs(args)
    ann = Annotator(args.model, probes, args.batch)

    if args.check:
        rng = np.random.default_rng(0)
        for i in rng.choice(len(corpus), 3, replace=False):
            text = doc_text(corpus[i], sketches.get(corpus[i]["_id"]))
            p, _ = ann(text)
            for j in rng.choice(len(probes), 4, replace=False):
                print(f"doc {i} probe {j}: cached={p[j]:.4f} uncached={ann.uncached(text, probes[j]):.4f}")
        return

    docs = corpus[: args.limit] if args.limit else corpus
    idx = list(range(args.shard, len(docs), args.nshards))[args.sub::args.nsub]
    P = np.zeros((len(idx), len(probes)), dtype=np.float32)
    t0, prefix_toks = time.time(), 0
    for n, i in enumerate(idx):
        P[n], L = ann(doc_text(docs[i], sketches.get(docs[i]["_id"])))
        prefix_toks += L
        if (n + 1) % 20 == 0 or n + 1 == len(idx):
            dt = time.time() - t0
            print(f"shard {args.shard}: {n + 1}/{len(idx)} docs, {dt / (n + 1):.2f} s/doc, "
                  f"{(n + 1) * len(probes) / dt:.0f} probe-evals/s", flush=True)

    out = ROOT / "annotations"
    out.mkdir(exist_ok=True)
    tag = f"{args.tag}_s{args.shard}of{args.nshards}"
    if args.nsub > 1:  # redo one shard across several GPUs; the sub-files are joined afterwards
        tag += f"_sub{args.sub}of{args.nsub}"
    np.save(out / f"{tag}.npy", P)
    json.dump({"doc_idx": idx, "seconds": time.time() - t0, "missing": 0, "model": args.model,
               "sketch": not args.no_sketch, "prefix_tokens": prefix_toks,
               "suffix_tokens": int(ann.lens.sum()) * len(idx)},
              open(out / f"{tag}.json", "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--bank", default="bank_k500.json")
    ap.add_argument("--tag", default="qwen3-8b_sketch")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--no-sketch", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--sub", type=int, default=0)
    ap.add_argument("--nsub", type=int, default=1)
    ap.add_argument("--queries", action="store_true", help="annotate query problems instead")
    ap.add_argument("--query-sketches", default="query_sketches.jsonl",
                    help="query sketch file: Sonnet by default, or Qwen's (query_sketches_qwen.jsonl)")
    main(ap.parse_args())
