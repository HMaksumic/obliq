"""Categorize-then-classify on OBLIQ Twitter-Conflict (72k tweets, 281 stance queries).

Opus induces a stance taxonomy from a random sample of tweets, never seeing a query
(categorize). Qwen3-8B assigns every tweet and query to it (classify): the taxonomy sits in a
cached system prompt, and each text costs two short forward passes, one over family letters and
one over category digits within the three likeliest families. Retrieval fuses category match,
family match and dense similarity by RRF.

    python tw_taxonomy.py induce
    python tw_taxonomy.py classify --shard 0 --nshards 5      # corpus, one GPU per shard
    python tw_taxonomy.py classify --queries
    python tw_taxonomy.py merge --nshards 5
    python tw_taxonomy.py eval --split dev
"""
import argparse
import json
import os
import random
import string
import time
from pathlib import Path

os.environ.setdefault("OBLIQ_TASK", "twitter")
import numpy as np

from common import TASK, evaluate, load, load_qrels

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "taxonomy_twitter"
CODES = [c for c in string.ascii_uppercase if c != "Z"]  # Z is "no stance"
N_SAMPLE = 2000
QSUF = "" if TASK == "twitter" else f"_{TASK}"

INDUCE = """Below are {n} tweets sampled at random from a collection about the 2025-26 military conflict involving Iran, Israel and the United States. Build a taxonomy of the stances these tweets take.

A stance is the position or claim a tweet advances, often implicitly: through irony, sarcasm, hedging, insinuation, selective framing or a joke, without stating it outright. Two tweets share a stance when a reader would say they are making the same point, even if they use completely different words, mention different people or events, or one is sarcastic and the other earnest.

Requirements:
- Organize it in two levels: between 15 and 25 families, each with between 3 and 9 specific stances.
- Define each stance by the position taken, not merely by topic. "Tweets about oil" is not a stance; "the war is really about oil and energy profits, not security" is.
- Include stances on all sides, and cover the implicit and sarcastic ones, not only explicit statements.
- Each specific stance should plausibly cover at least 0.3% of the collection and should be specific enough that two tweets in it really make the same point.
- Give each stance a short name and a one-sentence definition precise enough for another model to decide membership.
- Do not include a category for news reports, neutral updates or off-topic tweets; those will be handled separately.

TWEETS
{items}"""

SYSTEM = """You classify tweets about the 2025-26 military conflict involving Iran, Israel and the United States by the stance they take. A stance is the position a tweet advances, often implicitly (irony, sarcasm, insinuation, selective framing). Here is the taxonomy. Each stance has a code: a family letter followed by a digit.

{taxonomy}

## Z. No stance
Z1. Neutral news, a plain factual update, or off-topic.

Reply with only the code of the single best-fitting stance, for example B3."""

DOC_TASK = "Tweet:\n{text}\n\nWhich stance does this tweet take?"
QUERY_TASK = ("Someone is searching for tweets matching this description:\n{text}\n\n"
              "Which stance would those tweets take?")


def tax_schema():
    st = {"type": "object", "properties": {"name": {"type": "string"}, "definition": {"type": "string"}},
          "required": ["name", "definition"], "additionalProperties": False}
    fam = {"type": "object", "properties": {"family": {"type": "string"},
                                            "stances": {"type": "array", "items": st}},
           "required": ["family", "stances"], "additionalProperties": False}
    return {"type": "object", "properties": {"families": {"type": "array", "items": fam}},
            "required": ["families"], "additionalProperties": False}


def induce(args):
    import anthropic
    corpus = load()[0]
    sample = random.Random(0).sample(corpus, N_SAMPLE)
    items = "\n".join(f"- {' '.join(d['text'].split()[:60])}" for d in sample)
    client = anthropic.Anthropic(max_retries=5)
    t = time.time()
    with client.messages.stream(
            model="claude-opus-5-5", max_tokens=64000,
            output_config={"effort": "high", "format": {"type": "json_schema", "schema": tax_schema()}},
            messages=[{"role": "user", "content": INDUCE.format(n=len(sample), items=items)}]) as st:
        m = st.get_final_message()
    assert m.stop_reason == "end_turn", m.stop_reason
    tax = json.loads(next(b.text for b in m.content if b.type == "text"))
    OUT.mkdir(exist_ok=True)
    json.dump(tax, open(OUT / "taxonomy.json", "w"), indent=1)
    json.dump([d["_id"] for d in sample], open(OUT / "sample_ids.json", "w"))
    u = m.usage
    print(f"{len(tax['families'])} families, {sum(len(f['stances']) for f in tax['families'])} stances; "
          f"{u.input_tokens:,} in / {u.output_tokens:,} out "
          f"(~${u.input_tokens * 4e-6 + u.output_tokens * 20e-6:.2f}), {time.time() - t:.0f}s")


def flat():
    """[(family index, family code, digit, name, definition)]; the Z1 'no stance' row comes last."""
    tax = json.load(open(OUT / "taxonomy.json"))
    fams = tax["families"]
    assert len(fams) <= len(CODES) and all(len(f["stances"]) <= 9 for f in fams)
    rows = [(fi, CODES[fi], j + 1, s["name"], s["definition"])
            for fi, f in enumerate(fams) for j, s in enumerate(f["stances"])]
    return rows + [(len(fams), "Z", 1, "No stance", "Neutral news, a plain factual update, or off-topic.")]


def render_taxonomy():
    tax = json.load(open(OUT / "taxonomy.json"))
    lines = []
    for fi, f in enumerate(tax["families"]):
        lines.append(f"\n## {CODES[fi]}. {f['family']}")
        lines += [f"{CODES[fi]}{j + 1}. {s['name']}: {s['definition']}" for j, s in enumerate(f["stances"])]
    return "\n".join(lines).strip()


class Classifier:
    """Two-step multiple choice with the taxonomy as a cached prefix."""

    def __init__(self, model="Qwen/Qwen3-8B", top_fams=3, kv_tokens=60_000):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(
            model, torch_dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
        self.rows = flat()
        self.nfam = self.rows[-1][0] + 1
        fam_codes = [c for _, c, *_ in self.rows]
        self.fam_letters = list(dict.fromkeys(fam_codes))  # family order, Z last
        self.fam_ids = [self._id(c) for c in self.fam_letters]
        self.digit_ids = [self._id(str(d)) for d in range(1, 10)]
        self.size = [fam_codes.count(c) for c in self.fam_letters]
        self.offset = np.cumsum([0] + self.size[:-1])
        self.top = top_fams
        system = SYSTEM.format(taxonomy=render_taxonomy())
        full = self._render(system, "TEXT")
        self.prefix_text = full[: full.index("<|im_start|>user")]
        pids = torch.tensor([self.tok.encode(self.prefix_text, add_special_tokens=False)], device="cuda")
        with torch.inference_mode():
            self.legacy = self.model.model(input_ids=pids, use_cache=True).past_key_values.to_legacy_cache()
        self.P = pids.shape[1]
        self.kv_tokens = kv_tokens
        print(f"taxonomy prefix: {self.P} tokens, {len(self.rows)} stances in {self.nfam} families", flush=True)

    def _id(self, s):
        ids = self.tok.encode(s, add_special_tokens=False)
        assert len(ids) == 1, s
        return ids[0]

    def _render(self, system, user):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)

    def _suffix(self, text, task):
        full = self._render("SYS", task.format(text=text[:2000]))
        return self.tok.encode(full[full.index("<|im_start|>user"):], add_special_tokens=False)

    def _next_logits(self, seqs, ids):
        """Logits restricted to `ids` at the last token of each suffix sequence."""
        torch = self.torch
        from transformers import DynamicCache
        out = []
        bs = max(1, self.kv_tokens // (self.P + max(map(len, seqs))))
        for s in range(0, len(seqs), bs):
            chunk = seqs[s: s + bs]
            B, L = len(chunk), max(map(len, chunk))
            x = torch.tensor([q + [0] * (L - len(q)) for q in chunk], device="cuda")
            lens = torch.tensor([len(q) for q in chunk], device="cuda")
            cache = DynamicCache.from_legacy_cache(
                tuple((k.expand(B, -1, -1, -1), v.expand(B, -1, -1, -1)) for k, v in self.legacy))
            h = self.model.model(input_ids=x, past_key_values=cache, use_cache=True).last_hidden_state
            h = h[torch.arange(B, device="cuda"), lens - 1]
            out.append((h @ self.model.lm_head.weight[ids].T).float())
        return torch.cat(out)

    def __call__(self, texts, task, allow_none=True):
        """Returns an (n, n_stances) matrix: p(family) * p(stance | family) for the top families.
        Queries always describe some stance, so they are classified with "no stance" masked out."""
        torch = self.torch
        with torch.inference_mode():
            sfx = [self._suffix(t, task) for t in texts]
            z = self._next_logits(sfx, self.fam_ids)
            if not allow_none:
                z[:, -1] = -float("inf")
            pf = torch.softmax(z, -1)
            top = pf.topk(self.top, -1).indices.cpu().numpy()
            seqs = [sfx[i] + [self.fam_ids[f]] for i in range(len(texts)) for f in top[i]]
            zd = self._next_logits(seqs, self.digit_ids).cpu().numpy()
        pf = pf.cpu().numpy()
        M = np.zeros((len(texts), len(self.rows)), dtype=np.float32)
        for i in range(len(texts)):
            for j, f in enumerate(top[i]):
                n = self.size[f]
                z = zd[i * self.top + j, :n]
                p = np.exp(z - z.max())
                M[i, self.offset[f]: self.offset[f] + n] = pf[i, f] * p / p.sum()
        return M


def classify(args):
    corpus, queries, _ = load()
    if args.queries:
        # Query labels are per task (real twitter vs twitter_synth); corpus labels are shared.
        texts, task, name = [q["text"] for q in queries], QUERY_TASK, "queries" + QSUF
        idx = list(range(len(texts)))
    else:
        texts, task = [d["text"] for d in corpus], DOC_TASK
        idx = list(range(args.shard, len(texts), args.nshards))[: args.limit or None]
        name = f"corpus_s{args.shard}of{args.nshards}"
    clf = Classifier()
    M, t0 = [], time.time()
    for s in range(0, len(idx), 256):
        M.append(clf([texts[i] for i in idx[s: s + 256]], task, allow_none=not args.queries))
        n = min(s + 256, len(idx))
        print(f"{name}: {n}/{len(idx)}, {(time.time() - t0) / n * 1000:.0f} ms/text", flush=True)
    np.save(OUT / f"labels_{name}.npy", np.concatenate(M))
    json.dump(idx, open(OUT / f"labels_{name}.json", "w"))


def merge(args):
    n = len(load()[0])
    M = None
    for s in range(args.nshards):
        part = np.load(OUT / f"labels_corpus_s{s}of{args.nshards}.npy")
        idx = json.load(open(OUT / f"labels_corpus_s{s}of{args.nshards}.json"))
        M = np.zeros((n, part.shape[1]), np.float32) if M is None else M
        M[idx] = part
    np.save(OUT / "labels_corpus.npy", M)
    print("merged", M.shape, "unlabeled rows:", int((M.sum(1) == 0).sum()))


def split(n_dev=81):
    path = ROOT / "rerank" / "split_twitter.json"
    if not path.exists():
        qids = sorted(q["_id"] for q in load()[1])
        dev = sorted(random.Random(0).sample(qids, n_dev))
        json.dump({"dev": dev, "test": [q for q in qids if q not in set(dev)]}, open(path, "w"))
    return json.load(open(path))


def scores(dense_name="qwen3-0.6b", weights=(1, 1, 1)):
    """RRF of stance match, family match and dense; tiny dense tie-breaks inside the match scores."""
    from score import rrf
    rows = flat()
    D, Q = np.load(OUT / "labels_corpus.npy"), np.load(OUT / f"labels_queries{QSUF}.npy")
    D[:, -1] = Q[:, -1] = 0  # "no stance" never counts as a match
    fam = np.array([fi for fi, *_ in rows])
    to_fam = np.eye(fam.max() + 1)[fam]
    dense = np.load(ROOT / "runs" / TASK / f"{dense_name}_scores.npy")
    tie = (dense - dense.min()) / (dense.max() - dense.min()) * 1e-3
    parts = [Q @ D.T + tie, (Q @ to_fam) @ (D @ to_fam).T + tie, dense]
    return rrf(*[p for p, w in zip(parts, weights) if w])


def eval_(args):
    from score import run_of
    corpus, queries, ex = load()
    ids = [d["_id"] for d in corpus]
    keep = None if args.split == "all" else set(split()[args.split])
    sub = lambda run: run if keep is None else {q: r for q, r in run.items() if q in keep}
    R = lambda S: sub(run_of(S, queries, ids, ex))
    dense = np.load(ROOT / "runs" / TASK / "qwen3-0.6b_scores.npy")
    print(f"{'system':32s} gold nDCG@10  R@100 | pool nDCG@10  R@100  ({args.split})")
    for name, w in [("dense", None), ("stance match (+dense ties)", (1, 0, 0)),
                    ("stance + family", (1, 1, 0)), ("stance + dense", (1, 0, 1)),
                    ("stance + family + dense", (1, 1, 1))]:
        run = R(dense) if w is None else R(scores(weights=w))
        g, p = evaluate(run), evaluate(run, "qrels_pool.tsv")
        print(f"{name:32s} {g['ndcg@10']:11.3f} {g['recall@100']:6.3f} | {p['ndcg@10']:11.3f} {p['recall@100']:6.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["induce", "classify", "merge", "eval"])
    ap.add_argument("--queries", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    a = ap.parse_args()
    {"induce": induce, "classify": classify, "merge": merge, "eval": eval_}[a.cmd](a)
