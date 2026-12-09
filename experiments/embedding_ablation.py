"""Embedding ablation: how much of the feedback loop's gain needs an authorship encoder?

Every arm runs twice, once in LUAR-MUD space and once in Qwen3-Embedding-0.6B space (a general-purpose topical
embedder; embed.py qwen3), with the same verifier draws, so each LUAR - Qwen3 difference is paired. Evaluation
only: no API calls, nothing is tuned, the configurations are the frozen ones.

Arms (feedback.RobustRocchio, which takes any embedding matrix):
  first     the embedding alone (raw normalized vectors)
  cascade   verifier on the first stage's top 50 (2 x 25, no update)
  loop      frozen loop: centered, Rocchio beta 2, gamma 1, 2 x 25
  robust    robust Rocchio without Style-Embedding (CSLS k 10 w 0.5, shrink 4, 5 x 10), so neither space gets a
            second style model
  robust+S  run 3's robust Rocchio, Style-Embedding at 0.05 (LUAR only; reference)

Verifier models:
  perfect   gold labels
  sim       synthetic: the fitted confusion model (results/rocchio_lab_noise.json), as in rocchio_lab.py.
            real: Sonnet's measured yes-rates by doc type over every cached real verdict (gold, wrong-author
            non-filler, filler), so both spaces face the same noise
  hybrid    real only: the cached Sonnet verdict where one exists (run 2 via OpenRouter, run 3 via Prime), else a
            sim draw. LUAR's cascade and loop are fully cached, so they reproduce run 3 exactly.

Query sets: synthetic, the 900-query selection set of rocchio_lab.py (tune split + 800 extra); real, all 512.
CIs resample query authors (real: the 55 authors; synthetic: one author per query), 10,000 times.

    OBLIQ_TASK=writing_synth2 python experiments/embedding_ablation.py
    OBLIQ_TASK=writing python experiments/embedding_ablation.py
"""
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy.special import expit

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "src")]  # experiments/, src/
import feedback as F
import qac_sim as S
from common import REAL, ROOT, TASK, is_synthetic, load, load_embeddings, load_qrels, ndcg, read_json, read_jsonl, recall, runs_dir, gold_items

NB = 10000
SEEDS = (0, 1, 2, 3, 4)
REPS = ("luar", "qwen3")
BASE = {"alpha": 1.0, "beta": 2.0, "gamma": 1.0, "shrink": 0.0, "hub_k": 10, "hub_w": 0.0, "style_w": 0.0,
        "schedule": [25, 25]}
ARMS = {
    "cascade": dict(BASE, alpha=None, beta=0.0, gamma=0.0),
    "loop": dict(BASE),
    "robust": dict(BASE, shrink=4.0, hub_w=0.5, schedule=[10] * 5),
}
REF = ("robust+S", dict(F.CANDIDATE_B))
SYN = is_synthetic()
OUT = ROOT / "results" / f"embedding_ablation_{'synth' if SYN else 'real'}.txt"


# ---------------------------------------------------------------- data

corpus, queries, excluded = load()
ids, items = gold_items(corpus, queries, excluded, load_qrels())
N = len(ids)
emb = {r: list(load_embeddings(r)) for r in REPS + ("style",)}
for r, (X, Qe) in emb.items():
    assert X.shape[0] == N and Qe.shape[0] == len(queries), (r, X.shape, Qe.shape)

if SYN:
    author = np.array([(int(d) - 1) // 10 for d in ids])  # synth_writing.py numbers each author's 10 posts consecutively
    tune, _ = S.split(items)
    for it in tune:
        it["author"] = int(author[it["ban"][0]])
    qa = {int(author[np.flatnonzero(np.isin(ids, excluded[q["_id"]]))[0]]) for q in queries}
    extra = []
    for a in sorted(set(range(author.max() + 1)) - qa):  # rocchio_lab.Data's extra queries
        docs = sorted(np.flatnonzero(author == a), key=lambda i: int(ids[i]))
        extra.append({"qid": f"x{a:04d}", "doc": docs[0], "rel": {ids[d]: 1 for d in docs[1:]},
                      "gold": set(docs[1:]), "ban": np.array([docs[0]]), "author": a})
    rows = np.array([it["doc"] for it in extra])
    for r in emb:  # an extra query's vector is its snippet's doc row, appended to the query matrix
        emb[r][1] = np.vstack([emb[r][1], emb[r][0][rows]])
    for j, it in enumerate(extra):
        it["qi"] = len(queries) + j
    order = tune + extra
    NF = None
else:
    order = items
    nonfiller = set()
    for it in order:
        nonfiller |= set(it["gold"]) | set(it["ban"].tolist())
    NF = np.zeros(N, bool)
    NF[list(nonfiller)] = True
    assert NF.sum() == 513
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for it in order:
        docs = sorted(it["gold"]) + it["ban"].tolist()
        for d in docs[1:]:
            parent[find(docs[0])] = find(d)
    for it in order:
        it["author"] = find(int(it["ban"][0]))

authors = sorted({it["author"] for it in order})
aidx = np.array([authors.index(it["author"]) for it in order])
rng = np.random.default_rng(0)


# ---------------------------------------------------------------- verifier

class Verifier:
    def __init__(self, model, seed):
        self.model, self.seed = model, seed
        self.asked = self.hits = 0

    def draws(self, it):
        qn = zlib.crc32(it["qid"].encode())
        r = np.random.default_rng([self.seed, qn, 17])
        u = r.random(N)
        ua = r.random(author.max() + 1) if SYN else None
        return u, ua

    def __call__(self, it, docs, cache_u):
        docs = np.asarray(docs)
        g = np.isin(docs, list(it["gold"]))
        if self.model == "perfect":
            return g.astype(int)
        u, ua = cache_u
        if SYN:
            m = NOISE["confusion"]
            conf = ua < expit(m["pi_logit"])
            pa = np.where(conf[author[docs]], m["pc"], m["p0"])
            y = np.where(g, u[docs] >= NOISE["miss"], u[docs] < pa).astype(int)
        else:
            pa = np.where(NF[docs], RATES["nonfiller"], RATES["filler"])
            y = np.where(g, u[docs] < RATES["gold"], u[docs] < pa).astype(int)
        if self.model == "hybrid":
            for j, d in enumerate(docs):
                c = CACHE.get((it["qid"], ids[d]))
                self.asked += 1
                if c is not None:
                    y[j], self.hits = c, self.hits + 1
        return y


if SYN:
    NOISE = read_json(ROOT / "results" / "rocchio_lab_noise.json")
    MODELS = ("perfect", "sim")
else:
    CACHE = {}
    for f in ("qac_live_final.jsonl", "qac_live_run3.jsonl"):
        for r in read_jsonl(runs_dir() / f):
            CACHE.update({(r["qid"], d): y for d, y in zip(r["docs"], r["verdicts"])})
    pos = {d: i for i, d in enumerate(ids)}
    gold_of = {it["qid"]: it["gold"] for it in order}
    cnt = {"gold": [0, 0], "nonfiller": [0, 0], "filler": [0, 0]}
    for (q, d), y in CACHE.items():
        i = pos[d]
        k = "gold" if i in gold_of[q] else "nonfiller" if NF[i] else "filler"
        cnt[k][0] += y
        cnt[k][1] += 1
    RATES = {k: a / b for k, (a, b) in cnt.items()}
    MODELS = ("perfect", "sim", "hybrid")


# ---------------------------------------------------------------- one query

def full_order(run):
    group = np.ones(N, np.int8)
    for d, y in run.lab.items():
        group[d] = 0 if y == 1 else 2
    group[run.it["ban"]] = 3
    o = np.lexsort((-run.score, group))
    return o[group[o] < 3]


def metrics(it, o, judged=None):
    top = [ids[i] for i in o[:100]]
    m = {"ndcg": ndcg(top, it["rel"]), "r100": recall(top, it["rel"])}
    if judged is not None:
        m["found"] = len(set(judged) & it["gold"]) / len(it["gold"])
    if NF is not None:
        m["ndcg_nf"] = ndcg([ids[i] for i in o[NF[o]][:10]], it["rel"])
        if judged is not None:
            j = np.array(judged)
            g = np.isin(j, list(it["gold"]))
            m["j_gold"], m["j_nf"], m["j_fill"] = g.sum(), (NF[j] & ~g).sum(), (~NF[j]).sum()
    return m


def run_arm(it, hp, X, Qe, Xs, Qs, ver, u):
    run = F.RobustRocchio(hp, it, X, Qe, Xs, Qs)
    judged = []
    for t in range(len(run.schedule)):
        docs = run.pick(t)
        judged += docs
        run.observe(docs, ver(it, docs, u).tolist())
    assert len(judged) == 50 and len(set(judged)) == 50
    return metrics(it, full_order(run), judged)


def first_stage(it, X, Qe):
    P, Pq = S.transform(X, Qe, None)
    s = P @ Pq[it["qi"]]
    s[it["ban"]] = -np.inf
    o = np.argsort(-s, kind="stable")
    return metrics(it, o[: N - len(it["ban"])])


# ---------------------------------------------------------------- run

def cl_mean(v):
    v = np.asarray(v, float)
    s, n = np.bincount(aidx, v, len(authors)), np.bincount(aidx, None, len(authors))
    b = rng.integers(0, len(authors), (NB, len(authors)))
    m = s[b].sum(1) / n[b].sum(1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def fmt(t, sign=False):
    f = "+.3f" if sign else ".3f"
    return f"{t[0]:{f}} [{t[1]:{f}}, {t[2]:{f}}]"


def main():
    Xs, Qs = emb["style"]
    arms = [(r, a) for r in REPS for a in ARMS] + [("luar", REF[0])]
    res = {}  # (model, rep, arm) -> list of per-query metric dicts (averaged over seeds)
    cover = {}
    for model in MODELS:
        seeds = (0,) if model == "perfect" else SEEDS
        acc = {k: [] for k in arms}
        vers = {k: [Verifier(model, s) for s in seeds] for k in arms}
        for it in order:
            us = [vers[arms[0]][j].draws(it) for j in range(len(seeds))]
            for rep, arm in arms:
                X, Qe = emb[rep]
                hp = REF[1] if arm == REF[0] else ARMS[arm]
                ms = [run_arm(it, hp, X, Qe, Xs, Qs, vers[(rep, arm)][j], us[j]) for j in range(len(seeds))]
                acc[(rep, arm)].append({k: np.mean([m[k] for m in ms]) for k in ms[0]})
        for k in arms:
            res[(model, *k)] = acc[k]
            if model == "hybrid":
                v = vers[k]
                cover[k] = sum(x.hits for x in v) / max(1, sum(x.asked for x in v))
    for rep in REPS:
        fs = [first_stage(it, *emb[rep]) for it in order]
        for model in MODELS:
            res[(model, rep, "first")] = fs

    keys = ["ndcg", "r100"] + ([] if SYN else ["ndcg_nf"])
    lines = [f"== {TASK}: {len(order)} queries from {len(authors)} authors; author-clustered 95% CIs; "
             f"sim/hybrid averaged over {len(SEEDS)} verifier seeds"]
    if not SYN:
        lines.append("   sim verifier = Sonnet's yes-rate over every cached real verdict: gold "
                     f"{RATES['gold']:.3f}, wrong-author non-filler {RATES['nonfiller']:.3f}, filler {RATES['filler']:.3f}")
    names = ["first", *ARMS]
    for model in MODELS:
        lines.append(f"\n== verifier: {model}")
        hdr = "nDCG@10 full | R@100 | gold found in 50" + ("" if SYN else " | nDCG@10 non-filler only | judged gold / wrong NF / filler")
        lines.append(f"   {hdr}")
        for rep in REPS:
            for arm in names + ([REF[0]] if rep == "luar" else []):
                q = res[(model, rep, arm)]
                cells = [fmt(cl_mean([m[k] for m in q])) for k in ("ndcg", "r100")]
                cells.append(fmt(cl_mean([m["found"] for m in q])) if "found" in q[0] else "-")
                if not SYN:
                    cells.append(fmt(cl_mean([m["ndcg_nf"] for m in q])))
                    cells.append(" / ".join(f"{np.mean([m[k] for m in q]):.1f}" for k in ("j_gold", "j_nf", "j_fill"))
                                 if "j_gold" in q[0] else "-")
                cov = f"   (cached {cover[(rep, arm)]:.0%})" if (rep, arm) in cover else ""
                lines.append(f"   {rep:6s} {arm:9s} " + " | ".join(cells) + cov)
        lines.append("   gains within each space (nDCG@10" + ("" if SYN else "; full | non-filler only") + ")")
        for rep in REPS:
            for a, b in (("cascade", "first"), ("loop", "cascade"), ("robust", "loop"), ("loop", "first"), ("robust", "first")):
                qa_, qb = res[(model, rep, a)], res[(model, rep, b)]
                d = [fmt(cl_mean([x[k] - y[k] for x, y in zip(qa_, qb)]), True) for k in keys if k != "r100"]
                lines.append(f"   {rep:6s} {a} - {b}: " + " | ".join(d))
        lines.append("   LUAR - Qwen3, same arm (nDCG@10" + ("" if SYN else "; full | non-filler only") + ")")
        for arm in names:
            qa_, qb = res[(model, "luar", arm)], res[(model, "qwen3", arm)]
            d = [fmt(cl_mean([x[k] - y[k] for x, y in zip(qa_, qb)]), True) for k in keys if k != "r100"]
            lines.append(f"   {arm:9s} " + " | ".join(d))
        lines.append("   loop's gain over its own first stage kept by Qwen3: "
                     + ", ".join(f"{arm} {np.mean([m['ndcg'] for m in res[(model, 'qwen3', arm)]]) - np.mean([m['ndcg'] for m in res[(model, 'qwen3', 'first')]]):.3f}"
                                 f" of {np.mean([m['ndcg'] for m in res[(model, 'luar', arm)]]) - np.mean([m['ndcg'] for m in res[(model, 'luar', 'first')]]):.3f}"
                                 for arm in ("cascade", "loop", "robust")))
    text = "\n".join(lines) + "\n"
    OUT.write_text(text)
    print(text, flush=True)


if __name__ == "__main__":
    main()
