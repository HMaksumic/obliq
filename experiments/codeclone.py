"""POJ-104 code clones as a test bed for the verifier-feedback loop: can 50 verifier judgments per query lift a
zero-shot code embedder to fine-tuned state of the art? Simulation only: no API calls.

Task: CodeXGLUE Clone-detection-POJ-104, official test split (google/code_x_glue_cc_clone_detection_poj104,
revision 701869de): 12,000 C/C++ programs from 24 problems, 500 each. Every program is a query; the other 499
programs of its problem are its positives; the pool is all other test programs. Official metric MAP@R
(R = 499), computed as CodeXGLUE's evaluator does; nDCG@10 too.

Arms (the same update rule as feedback.RobustRocchio, vectorized over queries; `check` verifies it matches):
  first     zero-shot cosine, raw vectors
  cascade   judge the first stage's top 50 (2 x 25), no update; verified yes first
  loop      frozen loop: centered space, Rocchio beta 2 gamma 1, 2 x 25
  robust    loop + shrink 4 + CSLS hubness (k 10, w 0.5), 5 x 10
  nohub     robust without CSLS
Final ranking for every arm: verified positives, then unjudged docs, then verified negatives, each by score.

Simulated verifiers: perfect; "writing" = Sonnet's measured Writing-Style rates (misses 12.7%, false alarms 6%);
"weak" (misses 25%, false alarms 15%). Draws are keyed by (seed, query), so every space and arm sees the same.

    python experiments/codeclone.py data
    python experiments/codeclone.py embed unixcoder codesage-small-v2 ...
    python experiments/codeclone.py check unixcoder
    python experiments/codeclone.py sim [--limit N]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(os.environ.get("CODECLONE_RUNS", ROOT / "runs" / "codeclone"))
RES = Path(os.environ.get("CODECLONE_RESULTS", ROOT / "results"))
DATA = ("google/code_x_glue_cc_clone_detection_poj104", "701869dece36b32174ee48277eada423cdcf699c")
CAP = 1024  # token cap for every encoder
INSTRUCT = "Instruct: Given a C program, retrieve other programs that solve the same problem\nQuery: "
MODELS = {  # name -> (repo, revision, kind, prefix)
    "unixcoder": ("microsoft/unixcoder-base", "5604afdc964f6c53782a6813140ade5216b99006", "unixcoder", ""),
    "codesage-small-v2": ("codesage/codesage-small-v2", "4844c2f24b25e181aa43ca058cc73dd2622565c1", "codesage", ""),
    "codesage-base-v2": ("codesage/codesage-base-v2", "92eac4f44c8674638f039f1b0d8280f2539cb4c7", "codesage", ""),
    "codesage-large-v2": ("codesage/codesage-large-v2", "6e5d6dc15db3e310c37c6dbac072409f95ffa5c5", "codesage", ""),
    "qwen3-0.6b": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3", "st", ""),
    "qwen3-8b": ("Qwen/Qwen3-Embedding-8B", "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af", "st", ""),
    "qwen3-8b-instruct": ("Qwen/Qwen3-Embedding-8B", "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af", "st", INSTRUCT),
}
BASE = {"alpha": 1.0, "beta": 2.0, "gamma": 1.0, "shrink": 0.0, "hub_k": 10, "hub_w": 0.0, "schedule": [25, 25]}
ARMS = {
    "cascade": dict(BASE, alpha=None, beta=0.0, gamma=0.0),
    "loop": dict(BASE),
    "robust": dict(BASE, shrink=4.0, hub_w=0.5, schedule=[10] * 5),
    "nohub": dict(BASE, shrink=4.0, hub_w=0.0, schedule=[10] * 5),
}
VERIFIERS = {"perfect": (0.0, 0.0), "writing": (0.127, 0.060), "weak": (0.25, 0.15)}  # (miss, false alarm)
SEEDS = {"perfect": (0,), "writing": (0, 1, 2), "weak": (0, 1, 2)}
NB, REACH_K = 10000, 3


# ------------------------------------------------------------------ data and embeddings

def data():
    import pandas as pd
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(DATA[0], "data/test-00000-of-00001.parquet", repo_type="dataset", revision=DATA[1])
    df = pd.read_parquet(p)
    labels = df["label"].astype(str).to_numpy()
    probs = sorted(set(labels), key=lambda s: (len(s), s))
    y = np.array([probs.index(s) for s in labels])
    assert len(df) == 12000 and len(probs) == 24 and (np.bincount(y) == 500).all(), (len(df), len(probs))
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"id": df["id"].astype(str).tolist(), "code": df["code"].tolist(), "problem": probs},
              open(OUT / "corpus.json", "w"))
    np.save(OUT / "labels.npy", y)
    print(f"data: {len(df)} programs, {len(probs)} problems, median {int(df['code'].str.len().median())} chars")


def load_data():
    return json.load(open(OUT / "corpus.json")), np.load(OUT / "labels.npy")


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def batches(lens, budget):
    order = np.argsort(lens)
    i = 0
    while i < len(order):
        bs = max(1, min(256, budget // max(1, lens[order[min(len(order) - 1, i + 255)]])))
        yield order[i:i + bs]
        i += bs


def embed(name, smoke=False):
    import torch
    from transformers import AutoModel, AutoTokenizer
    repo, rev, kind, prefix = MODELS[name]
    codes = [prefix + c for c in load_data()[0]["code"]]
    if smoke:  # a few programs on CPU, nothing saved: does the encoder load and give unit vectors?
        codes = codes[:24]
    dev = device()
    dt = torch.bfloat16 if dev == "cuda" else torch.float32
    t0 = time.time()
    if kind == "st":
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(repo, revision=rev, device=dev, model_kwargs={"torch_dtype": dt})
        m.max_seq_length = CAP
        lens = np.array([min(CAP, len(t)) for t in m.tokenizer(codes, truncation=False)["input_ids"]])
        E = np.zeros((len(codes), m.get_sentence_embedding_dimension()), np.float32)
        with torch.inference_mode():
            for idx in batches(lens, 32768 if dev == "cuda" else 8192):
                E[idx] = m.encode([codes[j] for j in idx], batch_size=len(idx), normalize_embeddings=True,
                                  convert_to_numpy=True)
    else:
        if kind == "codesage":  # its remote code imports Conv1D from where transformers < 4.40 kept it
            import transformers.modeling_utils as mu
            from transformers.pytorch_utils import Conv1D
            mu.Conv1D = Conv1D
        tok = AutoTokenizer.from_pretrained(repo, revision=rev, trust_remote_code=kind == "codesage",
                                            **({"add_eos_token": True} if kind == "codesage" else {}))
        model = AutoModel.from_pretrained(repo, revision=rev, trust_remote_code=kind == "codesage",
                                          torch_dtype=dt).to(dev).eval()
        if kind == "unixcoder":  # unixcoder.py, encoder-only mode: <s> <encoder-only> </s> code </s>, mean pool
            ids = [[tok.cls_token_id, tok.convert_tokens_to_ids("<encoder-only>"), tok.sep_token_id]
                   + tok.convert_tokens_to_ids(tok.tokenize(c))[:CAP - 4] + [tok.sep_token_id] for c in codes]
            pad = tok.pad_token_id
        else:  # CodeSage: eos appended by the tokenizer; masked mean pool = the model's pooler_output
            ids = [t[:CAP - 1] + [tok.eos_token_id] if len(t) > CAP else t
                   for t in tok(codes, truncation=False)["input_ids"]]
            pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        lens = np.array([len(t) for t in ids])
        E = None
        with torch.inference_mode():
            for idx in batches(lens, 32768 if dev == "cuda" else 8192):
                L = lens[idx].max()
                x = torch.full((len(idx), L), pad, dtype=torch.long)
                am = torch.zeros((len(idx), L), dtype=torch.long)
                for r, j in enumerate(idx):
                    x[r, :lens[j]] = torch.tensor(ids[j])
                    am[r, :lens[j]] = 1
                x, am = x.to(dev), am.to(dev)
                h = model(input_ids=x, attention_mask=am)[0].float()
                v = (h * am[..., None]).sum(1) / am.sum(1, keepdim=True)
                v = torch.nn.functional.normalize(v, dim=-1).cpu().numpy()
                if E is None:
                    E = np.zeros((len(codes), v.shape[1]), np.float32)
                E[idx] = v
    assert np.isfinite(E).all()
    if smoke:
        print(f"smoke {name}: {E.shape}, norms {np.linalg.norm(E, axis=1).min():.3f}-{np.linalg.norm(E, axis=1).max():.3f}, "
              f"mean cos {float((E @ E.T).mean()):.3f}, {time.time() - t0:.0f}s on {dev}", flush=True)
        return
    np.save(OUT / f"{name}_emb.npy", E.astype(np.float32))
    print(f"embed {name}: {E.shape}, {(lens >= CAP).mean():.1%} truncated at {CAP} tokens, "
          f"{time.time() - t0:.0f}s on {dev}", flush=True)


# ------------------------------------------------------------------ vectorized feedback loop

class Space:
    def __init__(self, E, y, dev):
        import torch
        self.torch, self.dev = torch, dev
        X = E.astype(np.float64)
        raw = X / np.linalg.norm(X, axis=1, keepdims=True)
        C = X - X.mean(0)  # qac_sim.transform with alpha 1.0: centering (whitening shrunk fully to isotropic)
        cen = C / np.linalg.norm(C, axis=1, keepdims=True)
        self.P = {None: torch.tensor(raw, dtype=torch.float32, device=dev),
                  1.0: torch.tensor(cen, dtype=torch.float32, device=dev)}
        self.y = torch.tensor(y, device=dev)
        self.N = len(y)
        self._hub = {}

    def hub(self, alpha, k):
        if (alpha, k) not in self._hub:
            P, out = self.P[alpha], []
            for i in range(0, self.N, 2000):
                S = P[i:i + 2000] @ P.T
                S[self.torch.arange(len(S)), self.torch.arange(i, i + len(S))] = -float("inf")
                out.append(S.topk(k, dim=1).values.mean(1))
            self._hub[(alpha, k)] = self.torch.cat(out)
        return self._hub[(alpha, k)]


def draws(seed, qs, N):
    return np.stack([np.random.default_rng([seed, int(q), 17]).random(N) for q in qs]).astype(np.float32)


def run_arm(sp, qs, hp, verifier, seed):
    """One arm for a batch of query indices qs. Returns the final score matrix (group-major) and judged gold."""
    torch = sp.torch
    P, y = sp.P[hp["alpha"]], sp.y
    B, N = len(qs), sp.N
    qt = torch.tensor(qs, device=sp.dev)
    hubv = hp["hub_w"] * sp.hub(hp["alpha"], hp["hub_k"]) if hp["hub_w"] else 0.0
    q = P[qt]
    gold = y[None, :] == y[qt][:, None]
    miss, fa = VERIFIERS[verifier]
    u = torch.tensor(draws(seed, qs, N), device=sp.dev) if verifier != "perfect" else None
    blocked = torch.zeros((B, N), dtype=torch.bool, device=sp.dev)
    blocked[torch.arange(B), qt] = True
    group = torch.ones((B, N), dtype=torch.int8, device=sp.dev)
    pos_s, neg_s = torch.zeros_like(q), torch.zeros_like(q)
    npos, nneg = torch.zeros(B, device=sp.dev), torch.zeros(B, device=sp.dev)
    score = q @ P.T - hubv
    found = torch.zeros(B, device=sp.dev)
    for k in hp["schedule"]:
        idx = score.masked_fill(blocked, -float("inf")).topk(k, dim=1).indices
        g = gold.gather(1, idx)
        yes = g if u is None else torch.where(g, u.gather(1, idx) >= miss, u.gather(1, idx) < fa)
        found += g.sum(1)
        blocked.scatter_(1, idx, True)
        group.scatter_(1, idx, torch.where(yes, 0, 2).to(torch.int8))
        Pi = P[idx]
        pos_s += (Pi * yes[..., None]).sum(1)
        neg_s += (Pi * (~yes)[..., None]).sum(1)
        npos += yes.sum(1)
        nneg += (~yes).sum(1)
        v = q.clone()
        hp_ = npos > 0
        w = torch.where(hp_, hp["beta"] * npos / (npos + hp["shrink"]).clamp(min=1e-9), 0.0)
        v += w[:, None] * pos_s / npos.clamp(min=1)[:, None]
        v -= torch.where(nneg > 0, hp["gamma"], 0.0)[:, None] * neg_s / nneg.clamp(min=1)[:, None]
        score = v @ P.T - hubv
    # float64: in float32 an offset of 1e4 rounds scores to ~1e-3 and scrambles the order inside a group
    final = score.double() - 1e3 * group.double()
    final[torch.arange(B), qt] = -float("inf")
    return final, gold, found


def first_stage(sp, qs, alpha=None):
    torch = sp.torch
    qt = torch.tensor(qs, device=sp.dev)
    P = sp.P[alpha]
    s = P[qt] @ P.T
    s[torch.arange(len(qs)), qt] = -float("inf")
    return s, sp.y[None, :] == sp.y[qt][:, None]


def metrics(final, gold):
    """MAP@R (CodeXGLUE evaluator: R = the query's positives, top R predictions), nDCG@10, R@50; the query itself
    is excluded from gold."""
    import torch
    R = int(gold.sum(1)[0].item()) - 1  # every POJ-104 test problem has 500 programs
    top = final.topk(R, dim=1).indices
    rel = gold.gather(1, top).float()
    ranks = torch.arange(1, R + 1, device=final.device, dtype=torch.float32)
    ap = (rel * rel.cumsum(1) / ranks).sum(1) / R
    disc = 1 / torch.log2(ranks[:10] + 1)
    ndcg = (rel[:, :10] * disc).sum(1) / disc.sum()
    r50 = rel[:, :50].sum(1) / R
    return {"map_r": ap.cpu().numpy(), "ndcg10": ndcg.cpu().numpy(), "r50": r50.cpu().numpy()}


def reach(sp, qs, seed=0):
    """Rocchio's premise: from the centroid of REACH_K random positives (centered space), MAP@R of the rest."""
    torch = sp.torch
    P, y = sp.P[1.0], sp.y.cpu().numpy()
    cents, excl = [], []
    for q in qs:
        r = np.random.default_rng([seed, int(q), 29])
        pick = r.choice(np.flatnonzero((y == y[q]) & (np.arange(len(y)) != q)), REACH_K, replace=False)
        cents.append(P[torch.tensor(pick, device=sp.dev)].mean(0))
        excl.append(np.r_[pick, q])
    s = torch.stack(cents) @ P.T
    for i, e in enumerate(excl):
        s[i, torch.tensor(e, device=sp.dev)] = -float("inf")
    gold = sp.y[None, :] == sp.y[torch.tensor(qs, device=sp.dev)][:, None]
    R = int(gold.sum(1)[0].item()) - 1 - REACH_K
    top = s.topk(R, dim=1).indices
    rel = gold.gather(1, top).float()
    ranks = torch.arange(1, R + 1, device=s.device, dtype=torch.float32)
    return ((rel * rel.cumsum(1) / ranks).sum(1) / R).cpu().numpy()


def separation(sp):
    """Mean centered cosine within a problem vs across problems."""
    P, y = sp.P[1.0], sp.y
    cent = sp.torch.stack([P[y == c].mean(0) for c in range(int(y.max()) + 1)])
    n = sp.torch.bincount(y).float()
    tot = (cent * n[:, None]).sum(0)
    within = (((cent * n[:, None]) ** 2).sum(1) - n) / (n * (n - 1))  # mean pairwise cosine inside each problem
    # across: (|sum|^2 - sum_c |sum_c|^2) / (N^2 - sum n_c^2)
    across = ((tot ** 2).sum() - ((cent * n[:, None]) ** 2).sum()) / (n.sum() ** 2 - (n ** 2).sum())
    return float(within.mean()), float(across)


# ------------------------------------------------------------------ check against feedback.RobustRocchio

def check(name, nq=30):
    sys.path.insert(0, str(ROOT / "src"))
    import feedback as F
    import torch
    _, y = load_data()
    E = np.load(OUT / f"{name}_emb.npy")
    sp = Space(E, y, "cpu")
    qs = np.random.default_rng(5).choice(len(y), nq, replace=False)
    bad = 0
    for arm, hp in ARMS.items():
        for ver in ("perfect", "writing"):
            final, gold, _ = run_arm(sp, qs, hp, ver, 0)
            for b, q in enumerate(qs):
                it = {"qi": int(q), "ban": np.array([q]), "gold": set(np.flatnonzero((y == y[q]) & (np.arange(len(y)) != q)).tolist())}
                run = F.RobustRocchio(dict(hp, style_w=0.0), it, E, E, None, None)
                u = draws(0, [q], len(y))[0]
                miss, fa = VERIFIERS[ver]
                for t in range(len(run.schedule)):
                    docs = run.pick(t)
                    g = np.isin(docs, list(it["gold"]))
                    ys = g if ver == "perfect" else np.where(g, u[docs] >= miss, u[docs] < fa)
                    run.observe(docs, ys.astype(int).tolist())
                ref = np.array(run.ranking(list(range(len(y))), k=499))
                ours = final[b].topk(499).indices.cpu().numpy()
                # a position agrees if the docs match, or are in the same group with reference scores within 1e-5:
                # float32 dot products differ by ~1e-7 across CPUs, which swaps near-tied docs
                grp = {d: 0 if v == 1 else 2 for d, v in run.lab.items()}
                same_grp = np.array([grp.get(a, 1) == grp.get(c, 1) for a, c in zip(ref, ours)])
                agree = np.mean((ref == ours) | (same_grp & (np.abs(run.score[ref] - run.score[ours]) < 1e-5)))
                if agree < 0.99:
                    bad += 1
                    print(f"   mismatch {arm} {ver} query {q}: {agree:.3f} of top 499 positions agree", flush=True)
    print(f"check {name}: {bad} of {len(ARMS) * 2 * nq} (arm, verifier, query) runs disagree with feedback.RobustRocchio",
          flush=True)
    return bad == 0


# ------------------------------------------------------------------ simulation and report

def boot(v, prob, rng):
    """Mean and 95% CI resampling the 24 problems (queries clustered by problem)."""
    G = prob.max() + 1
    s, n = np.bincount(prob, v, G), np.bincount(prob, None, G)
    b = rng.integers(0, G, (NB, G))
    m = s[b].sum(1) / n[b].sum(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def sim(limit=None, bs=500):
    import torch
    corpus, y = load_data()
    dev = device() if device() != "mps" else "cpu"
    names = [n for n in MODELS if (OUT / f"{n}_emb.npy").exists()]
    qs_all = np.arange(len(y)) if not limit else np.sort(np.random.default_rng(0).choice(len(y), limit, replace=False))
    prob = y[qs_all]
    res = {"queries": len(qs_all), "spaces": {}}
    lines = [f"== POJ-104 test: {len(qs_all)} queries of {len(y)} programs, 24 problems, R = 499; 95% CIs resample "
             f"the 24 problems; verifiers (miss, false alarm): " + ", ".join(f"{k} {v}" for k, v in VERIFIERS.items())]
    for name in names:
        t0 = time.time()
        sp = Space(np.load(OUT / f"{name}_emb.npy"), y, dev)
        out = {"first": {}, "first_centered": {}, "reach": None, "arms": {}}
        per = {"first": [], "first_centered": [], "reach": []}
        for i in range(0, len(qs_all), bs):
            qs = qs_all[i:i + bs]
            per["first"].append(metrics(*first_stage(sp, qs)))
            per["first_centered"].append(metrics(*first_stage(sp, qs, 1.0)))
            per["reach"].append(reach(sp, qs))
        for k in ("first", "first_centered"):
            out[k] = {m: np.concatenate([d[m] for d in per[k]]) for m in per[k][0]}
        out["reach"] = np.concatenate(per["reach"])
        out["separation"] = separation(sp)
        for ver, seeds in SEEDS.items():
            for arm, hp in ARMS.items():
                acc = []
                for seed in seeds:
                    chunks = []
                    for i in range(0, len(qs_all), bs):
                        qs = qs_all[i:i + bs]
                        final, gold, found = run_arm(sp, qs, hp, ver, seed)
                        m = metrics(final, gold)
                        m["found"] = (found / 499).cpu().numpy()
                        chunks.append(m)
                    acc.append({m: np.concatenate([c[m] for c in chunks]) for m in chunks[0]})
                out["arms"][(ver, arm)] = {m: np.mean([a[m] for a in acc], 0) for m in acc[0]}
        res["spaces"][name] = out
        print(f"sim {name}: {time.time() - t0:.0f}s", flush=True)
        write_report(res, prob, lines)
    return res


def write_report(res, prob, head):
    rng = np.random.default_rng(0)
    L = list(head)
    L.append("\n== zero-shot first stage and Rocchio's premise (no verifier)")
    L.append(f"   {'space':20s} {'MAP@R raw':>22s} {'MAP@R centered':>22s} {'nDCG@10':>8s} {'R@50':>6s} "
             f"{'reach (centroid of 3)':>24s} {'cos within / across':>20s}")
    for n, o in res["spaces"].items():
        a, c = o["first"], o["first_centered"]
        L.append(f"   {n:20s} {fmt(boot(a['map_r'], prob, rng)):>22s} {fmt(boot(c['map_r'], prob, rng)):>22s} "
                 f"{a['ndcg10'].mean():8.3f} {a['r50'].mean():6.3f} {fmt(boot(o['reach'], prob, rng)):>24s} "
                 f"{o['separation'][0]:9.3f} / {o['separation'][1]:.3f}")
    for ver in SEEDS:
        L.append(f"\n== verifier {ver}: MAP@R per arm | gain over the cascade [CI] | nDCG@10 | share of the 499 gold "
                 f"judged in 50")
        for n, o in res["spaces"].items():
            A = o["arms"]
            cas = A[(ver, "cascade")]["map_r"]
            row = " ".join(f"{arm} {A[(ver, arm)]['map_r'].mean():.3f}" for arm in ARMS)
            gains = " ".join(f"{arm} {fmt(boot(A[(ver, arm)]['map_r'] - cas, prob, rng), True)}"
                             for arm in ARMS if arm != "cascade")
            nd = " ".join(f"{A[(ver, arm)]['ndcg10'].mean():.3f}" for arm in ARMS)
            fd = " / ".join(f"{A[(ver, arm)]['found'].mean():.3f}" for arm in ARMS)
            L.append(f"   {n:20s} {row} | {gains} | nDCG {nd} | found {fd}")
    txt = "\n".join(L) + "\n"
    RES.mkdir(parents=True, exist_ok=True)
    suffix = "" if res["queries"] == 12000 else f"_n{res['queries']}"
    (RES / f"codeclone_sim{suffix}.txt").write_text(txt)
    js = {n: {"first": {m: float(v.mean()) for m, v in o["first"].items()},
              "first_centered": {m: float(v.mean()) for m, v in o["first_centered"].items()},
              "reach": float(o["reach"].mean()), "separation": o["separation"],
              "arms": {f"{v}/{a}": {m: float(x.mean()) for m, x in d.items()} for (v, a), d in o["arms"].items()}}
          for n, o in res["spaces"].items()}
    json.dump({"queries": res["queries"], "spaces": js}, open(RES / f"codeclone_sim{suffix}.json", "w"), indent=1)
    print(txt, flush=True)


def fmt(t, sign=False):
    f = "+.3f" if sign else ".3f"
    return f"{t[0]:{f}} [{t[1]:{f}}, {t[2]:{f}}]"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "embed", "check", "sim"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.cmd == "data":
        data()
    elif a.cmd == "embed" and a.smoke:
        for n in a.names:
            embed(n, smoke=True)
    elif a.cmd == "embed":
        for n in a.names or list(MODELS):
            if (OUT / f"{n}_emb.npy").exists():
                print(f"embed {n}: exists, skipped", flush=True)
                continue
            embed(n)
    elif a.cmd == "check":
        sys.exit(0 if all(check(n) for n in a.names) else 1)
    else:
        sim(a.limit)
