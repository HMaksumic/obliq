"""Does Rocchio need the task's latent attribute encoded in the document space? (results/PREDICTION_attribute_encoding.md)

Two oblique tasks, several embedding spaces each, the same feedback arms and verifier budget everywhere:
  writing  x = authorship.    spaces: Qwen3-0.6B (topical), Style-Embedding, LUAR-MUD
  math     x = proof strategy. spaces: Qwen3-0.6B or OBLIQ-IR-3B on the benchmark's original inputs, on the
           problem text alone, or on problem + Sonnet
           sketch (runs/sketch_control, from dense_sketch_control.py at f1bfccc), an interpolation from
           Qwen3-problem to OBLIQ-sketch, and a circular oracle that appends one-hot gold-group labels

Per space:
  cohesion     how well the attribute is encoded, measured without Rocchio: for each query and each gold doc
               g, the other gold docs are retrieved with g as the query (centered space, the one Rocchio
               uses), scored by average precision, and averaged over g. "_nf" ranks among non-filler docs
               only (the 513 Writing / 188 Math docs that are a query or gold), which removes gold-vs-filler
               separation
  arms         first stage, cascade (verify top 50), frozen loop, robust Rocchio without Style-Embedding,
               all from embedding_ablation.ARMS; the feedback gain is robust - cascade
Verifiers (the same draws in every space, so differences between spaces are paired):
  perfect       gold labels
  wnoise        Sonnet's measured Writing-Style yes-rates (gold .873, wrong non-filler .060, filler .030)
  msonnet       math only: Sonnet's 0-3 grades from archive/rerank/grade-tax.jsonl, grade >= 2 = yes
                (gold .213, wrong non-filler .077, filler .067)
CIs resample gold groups (authors / strategy groups), 10,000 times. Evaluation only: nothing is tuned and
no API is called.

    python experiments/attribute_encoding.py                  # real Math + Writing -> results/attribute_encoding.{txt,json}
    python experiments/attribute_encoding.py writing_synth2   # synthetic selection set first -> ..._writing_synth2.{txt,json}
"""
import json
import pickle
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.special import expit
from scipy.stats import spearmanr

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "src")]  # experiments/, src/
import feedback as F
import qac_sim as S
from common import ROOT, gold_items, load, load_embeddings, load_qrels, ndcg, read_json

BASE = {"alpha": 1.0, "beta": 2.0, "gamma": 1.0, "shrink": 0.0, "hub_k": 10, "hub_w": 0.0, "style_w": 0.0,
        "schedule": [25, 25]}
ARMS = {  # embedding_ablation.ARMS (that module loads its data on import)
    "cascade": dict(BASE, alpha=None, beta=0.0, gamma=0.0),
    "loop": dict(BASE),
    "robust": dict(BASE, shrink=4.0, hub_w=0.5, schedule=[10] * 5),
    # post hoc (added after the first results): robust without the CSLS hubness term. On Math, gold docs are
    # hubbier than filler (59-79th percentile; Writing 23-27th), so CSLS pushes gold down there
    "robust-nohub": dict(BASE, shrink=4.0, hub_w=0.0, schedule=[10] * 5),
}
GAIN_ARMS = ("robust", "robust-nohub", "loop")  # each minus the cascade
NB = 10000
SEEDS = (0, 1, 2, 3, 4)
SC = ROOT / "runs" / "sketch_control" / "embeddings"
MATH_SPACES = {  # name -> (encoder, doc dir, query dir, expected role prefix)
    # the benchmark's own inputs: full query text with its instruction, problem-only docs capped at 1024 tokens
    # (OBLIQ-IR: the fp16 run, which reproduces sketch_control's .139181; the bf16 one does not)
    "qwen-baseline": ("qwen", "308defa5febd3a14", "66840c259d5da8b6", "baseline"),
    "obliq-baseline": ("obliq", "47fd903f240b6734", "404e71e5ad764b37", "baseline"),
    "qwen-problem": ("qwen", "11fc1a1f3cd953da", "af35fe8c7cc2e010", "problem"),
    "obliq-problem": ("obliq", "aa580aad28c357bf", "0a3a339a1a94b656", "problem"),
    "qwen-sketch": ("qwen", "885ea163e9ba7f6d", "b19bbfd343769b9b", "sketch"),
    "obliq-sketch": ("obliq", "7c420cbb290992ee", "1c00e03b58207995", "sketch"),
}
RATES = {
    "wnoise": {"gold": 0.873, "nonfiller": 0.060, "filler": 0.030},
    "msonnet": {"gold": 0.213, "nonfiller": 0.077, "filler": 0.067},
}
LAMBDAS = (0.25, 0.5, 0.75)
ORACLE_W = 0.25
DOC_ORACLE_W = (0.1, 0.25)
# math_embed.py variants, loaded from runs/math/ when present (-solution spaces are privileged probes)
MATH_EXTRA = ("e5-problem", "qwen-instruct", "qwen-insight", "nv-problem", "nv-sketch", "qwen-solution",
              "obliq-solution")
WRITING_EXTRA = ("styledistance", "luar_crud", "e5")
SYNTH = "writing_synth2"  # the synthetic Writing selection set (rocchio_lab.py): run it before any real query
NOISE = read_json(ROOT / "results" / "rocchio_lab_noise.json")  # fitted author-confusion model, synthetic only
LOGO_BASES = ("qwen-problem", "obliq-sketch")  # leave-one-group-out LDA projection on top of these
LDA = {"pca": 256, "r": 32, "shrink": 0.5, "lam": 0.5}  # fixed before running, not tuned
REACH_K, REACH_DRAWS = 3, 5


def unit(A):
    A = A.astype(np.float64)
    return A / np.linalg.norm(A, axis=1, keepdims=True)


def mix(a, b, lam):
    """Concatenate L2-normalized spaces so a cosine is (1 - lam) cos_a + lam cos_b."""
    return tuple(np.hstack([np.sqrt(1 - lam) * unit(x), np.sqrt(lam) * unit(y)]).astype(np.float32)
                 for x, y in zip(a, b))


def load_sc(enc, d, q, role):
    out = []
    for h, kind in ((d, "documents"), (q, "queries")):
        meta = read_json(SC / enc / h / "inputs.json")
        assert meta["role"] == f"{role}/{kind}", (h, meta["role"])
        out.append(np.load(SC / enc / h / "vectors.npy").astype(np.float32))
    return tuple(out)


def task_data(task):
    corpus, queries, excluded = load(task)
    ids, items = gold_items(corpus, queries, excluded, load_qrels(task=task))
    N = len(ids)
    author = None
    if task == SYNTH:
        # rocchio_lab.Data's 900-query selection set: the tune half of the 200 queries plus one query per author
        # without a query (first post = query, other 9 = gold). The eval half is never loaded here.
        author = np.array([(int(d) - 1) // 10 for d in ids])  # synth_writing.py numbers each author's 10 posts
        tune, _ = S.split(items)
        qa = {int(author[it["ban"][0]]) for it in items}
        extra = []
        for a in sorted(set(range(author.max() + 1)) - qa):
            docs = sorted(np.flatnonzero(author == a), key=lambda i: int(ids[i]))
            extra.append({"qid": f"x{a:04d}", "rel": {ids[d]: 1 for d in docs[1:]}, "gold": set(docs[1:]),
                          "ban": np.array([docs[0]]), "qi": len(queries) + len(extra)})
        items = tune + extra
        assert len(items) == 900, len(items)
    nf = set()
    for it in items:
        nf |= set(it["gold"]) | set(it["ban"].tolist())
    NF = np.zeros(N, bool)
    NF[list(nf)] = True
    if task == SYNTH:
        NF[:] = True  # no filler: every doc is some author's post
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for it in items:
        docs = sorted(it["gold"]) + it["ban"].tolist()
        for d in docs[1:]:
            parent[find(docs[0])] = find(d)
    for it in items:
        it["group"] = find(int(it["ban"][0]))
    if task in ("writing", SYNTH):
        spaces = {n: load_embeddings(n, task) for n in ("qwen3", "style", "luar")}
        for n in WRITING_EXTRA:  # embed.py luar_crud styledistance
            if (ROOT / "runs" / task / f"{n}_query_emb.npy").exists():
                spaces[n] = load_embeddings(n, task)
        verifiers = ("perfect", "wnoise")
        if task == SYNTH:
            rows = np.array([it["ban"][0] for it in items if it["qid"].startswith("x")])
            spaces = {n: (X, np.vstack([Qe, X[rows]])) for n, (X, Qe) in spaces.items()}  # extra queries = doc rows
            verifiers = ("perfect", "wnoise", "confusion")
    else:
        spaces = {k: load_sc(*v) for k, v in MATH_SPACES.items()}
        for lam in LAMBDAS:
            spaces[f"mix{lam:.2f}"] = mix(spaces["qwen-problem"], spaces["obliq-sketch"], lam)
        # circular positive control: gold groups get their own one-hot dimension; filler is dealt into random
        # groups of 6 so group membership alone does not separate gold from filler
        rng = np.random.default_rng(0)
        gid = np.full(N, -1)
        roots = sorted({find(int(d)) for d in nf})
        for d in nf:
            gid[d] = roots.index(find(int(d)))
        fill = np.flatnonzero(~NF)
        gid[rng.permutation(fill)] = len(roots) + np.arange(len(fill)) // 6
        H = np.zeros((N, gid.max() + 1), np.float32)
        H[np.arange(N), gid] = 1
        Hq = np.zeros((len(queries), H.shape[1]), np.float32)
        for it in items:
            Hq[it["qi"]] = H[it["ban"][0]]
        spaces[f"oracle{ORACLE_W:.2f}"] = mix(spaces["qwen-problem"], (H, Hq), ORACLE_W)
        # doc-only oracle: docs carry the group block, the query does not, so the first stage stays topical
        # (same ranking as qwen-problem) and only doc-to-doc geometry changes
        for w in DOC_ORACLE_W:
            Xo, _ = mix(spaces["qwen-problem"], (H, Hq), w)
            Qo = np.hstack([np.sqrt(1 - w) * unit(spaces["qwen-problem"][1]), np.zeros_like(Hq)]).astype(np.float32)
            spaces[f"oracle-docs{w:.2f}"] = (Xo, Qo)
        for n in MATH_EXTRA:
            if (ROOT / "runs" / "math" / f"{n}_query_emb.npy").exists():
                spaces[n] = load_embeddings(n, "math")
        verifiers = ("perfect", "wnoise", "msonnet")
    nq = max(it["qi"] for it in items) + 1
    for X, Qe in spaces.values():
        assert X.shape[0] == N and Qe.shape[0] >= nq and np.isfinite(X).all()
    groups = sorted({it["group"] for it in items})
    gidx = np.array([groups.index(it["group"]) for it in items])
    docgroup = np.full(N, -1)
    for d in nf:
        docgroup[d] = groups.index(find(int(d)))
    folds = {f"logo-{b}": b for b in LOGO_BASES} if task == "math" else {}
    return dict(task=task, ids=ids, items=items, N=N, NF=NF, spaces=spaces, verifiers=verifiers, gidx=gidx,
                ngroups=len(groups), docgroup=docgroup, folds=folds, author=author)


_PCA = {}


def lda_space(D, base, h):
    """Leave-one-group-out supervised space: an LDA projection fitted on every gold group except h (the query's),
    appended to the base space with weight LDA["lam"]. Group h's docs never enter the fit."""
    X, Qe = D["spaces"][base]
    P, Pq = S.transform(X, Qe, 1.0)
    if base not in _PCA:
        _PCA[base] = np.linalg.svd(P.astype(np.float64), full_matrices=False)[2][:LDA["pca"]].T
    V = _PCA[base]
    Z, Zq = P @ V, Pq @ V
    dg = D["docgroup"]
    tr = np.flatnonzero((dg >= 0) & (dg != h))
    mu = Z.mean(0)
    Sw = np.zeros((V.shape[1],) * 2)
    Sb = np.zeros_like(Sw)
    for g in np.unique(dg[tr]):
        Zg = Z[tr[dg[tr] == g]]
        m = Zg.mean(0)
        Sw += (Zg - m).T @ (Zg - m)
        Sb += len(Zg) * np.outer(m - mu, m - mu)
    Sw /= len(tr)
    Sb /= len(tr)
    Sw = (1 - LDA["shrink"]) * Sw + LDA["shrink"] * np.trace(Sw) / len(Sw) * np.eye(len(Sw))
    w, W = eigh(Sb, Sw)
    W = W[:, np.argsort(-w)[:LDA["r"]]]
    return mix((P, Pq), (Z @ W, Zq @ W), LDA["lam"])


# ---------------------------------------------------------------- measures

def ap_rows(Sc, rel_cols):
    """Mean average precision of rel_cols over the rows of Sc (-inf entries are excluded); NaN if no row has a
    relevant doc (a query with one gold doc)."""
    out = []
    for s, rel in zip(Sc, rel_cols):
        if not len(rel):
            continue
        r = np.sort([(s > s[j]).sum() + 1 for j in rel])
        out.append(np.mean(np.arange(1, len(r) + 1) / r))
    return float(np.mean(out)) if out else np.nan


def cohesion(D, it, X, Qe):
    P, _ = S.transform(X, Qe, 1.0)
    gold = sorted(it["gold"])
    res = {}
    for key, cand in (("coh", np.ones(D["N"], bool)), ("coh_nf", D["NF"])):
        Sc = (P[gold] @ P.T).astype(np.float64)
        Sc[:, ~cand] = -np.inf
        Sc[:, it["ban"]] = -np.inf
        Sc[np.arange(len(gold)), gold] = -np.inf
        res[key] = ap_rows(Sc, [[g2 for g2 in gold if g2 != g] for g in gold])
    return res


def reach(D, it, X, Qe):
    """What Rocchio relies on: confirm REACH_K random gold docs, then rank the corpus by (a) their centroid and
    (b) the frozen loop's vector q + 2 * centroid; average precision of the remaining gold. NaN with < K + 1 gold."""
    P, Pq = S.transform(X, Qe, 1.0)
    gold = np.array(sorted(it["gold"]))
    if len(gold) < REACH_K + 1:
        return {"reach": np.nan, "reach_q": np.nan}
    r = np.random.default_rng(zlib.crc32(it["qid"].encode()))
    acc = {"reach": [], "reach_q": []}
    for _ in range(REACH_DRAWS):
        pick = r.choice(gold, REACH_K, replace=False)
        c = P[pick].mean(0)
        rest = [g for g in gold if g not in pick]
        for key, v in (("reach", c), ("reach_q", Pq[it["qi"]] + 2 * c)):
            s = (P @ v).astype(np.float64)
            s[pick] = -np.inf
            s[it["ban"]] = -np.inf
            acc[key].append(ap_rows([s], [rest]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def measure(D, items, X, Qe, per, name, arms=None):
    """Every per-query measure of one space for the given items, appended to per's lists; with arms, only those
    feedback arms (for spaces cached before an arm was added)."""
    for it in ([] if arms else items):
        c, r, f = cohesion(D, it, X, Qe), reach(D, it, X, Qe), first_stage(D, it, X, Qe)
        for k, v in {**c, **r}.items():
            per.setdefault((name, k), []).append(v)
        for k in ("ndcg", "ndcg_nf"):
            per.setdefault((name, "first", k), []).append(f[k])
    for model in D["verifiers"]:
        seeds = (0,) if model == "perfect" else SEEDS
        for arm, hp in ARMS.items():
            if arms and arm not in arms:
                continue
            for it in items:
                ms = [run_arm(D, it, hp, X, Qe, model, draws(D, s, it, model)) for s in seeds]
                for k in ms[0]:
                    per.setdefault((name, model, arm, k), []).append(np.mean([m[k] for m in ms]))


def metrics(D, it, o, judged=None):
    ids, NF = D["ids"], D["NF"]
    m = {"ndcg": ndcg([ids[i] for i in o[:10]], it["rel"]),
         "ndcg_nf": ndcg([ids[i] for i in o[NF[o]][:10]], it["rel"])}
    if judged is not None:
        m["found"] = len(set(judged) & it["gold"]) / len(it["gold"])
    return m


def first_stage(D, it, X, Qe):
    P, Pq = S.transform(X, Qe, None)
    s = P @ Pq[it["qi"]]
    s[it["ban"]] = -np.inf
    o = np.argsort(-s, kind="stable")
    return metrics(D, it, o[: D["N"] - len(it["ban"])])


def draws(D, seed, it, model):
    """The verifier's random numbers for one query and seed: one per doc, plus one per author for confusion.
    Keyed by (seed, query), so every space and arm sees the same draws."""
    qn = zlib.crc32(it["qid"].encode())
    r = np.random.default_rng([seed, qn, 17])
    u = r.random(D["N"])
    if model == "confusion":  # same generator and order as embedding_ablation.Verifier.draws
        return u, r.random(D["author"].max() + 1)
    return u


def verdicts(D, it, docs, model, u):
    docs = np.asarray(docs)
    g = np.isin(docs, list(it["gold"]))
    if model == "perfect":
        return g.astype(int)
    if model == "confusion":  # rocchio_lab's selection noise: whole authors get mistaken for the query's
        u, ua = u
        m = NOISE["confusion"]
        conf = ua < expit(m["pi_logit"])
        pa = np.where(conf[D["author"][docs]], m["pc"], m["p0"])
        return np.where(g, u[docs] >= NOISE["miss"], u[docs] < pa).astype(int)
    r = RATES[model]
    pa = np.where(D["NF"][docs], r["nonfiller"], r["filler"])
    return np.where(g, u[docs] < r["gold"], u[docs] < pa).astype(int)


def run_arm(D, it, hp, X, Qe, model, u):
    run = F.RobustRocchio(hp, it, X, Qe, None, None)
    judged = []
    for t in range(len(run.schedule)):
        docs = run.pick(t)
        judged += docs
        run.observe(docs, verdicts(D, it, docs, model, u).tolist())
    assert len(judged) == 50 and len(set(judged)) == 50
    group = np.ones(D["N"], np.int8)
    for d, y in run.lab.items():
        group[d] = 0 if y == 1 else 2
    group[it["ban"]] = 3
    o = np.lexsort((-run.score, group))
    return metrics(D, it, o[group[o] < 3], judged)


def cl(D, v, rng):
    """Mean, group-bootstrap CI and group-weighted mean; NaN entries (cohesion of a query with one gold doc) are
    left out."""
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    gi, G = D["gidx"][ok], D["ngroups"]
    s, n = np.bincount(gi, v[ok], G), np.bincount(gi, None, G)
    b = rng.integers(0, G, (NB, G))
    m = s[b].sum(1) / np.maximum(n[b].sum(1), 1)
    has = n > 0
    return (float(v[ok].mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)),
            float((s[has] / n[has]).mean()))


def fmt(t, sign=False):
    f = "+.3f" if sign else ".3f"
    return f"{t[0]:{f}} [{t[1]:{f}}, {t[2]:{f}}]"


# ---------------------------------------------------------------- run

def run_task(task):
    D = task_data(task)
    items, rng = D["items"], np.random.default_rng(0)
    cache = ROOT / "runs" / f"attribute_encoding_{task}.pkl"
    per = pickle.loads(cache.read_bytes()) if cache.exists() else {}  # (space, key) -> per-query values
    for name, (X, Qe) in D["spaces"].items():
        if (name, "coh") not in per:
            measure(D, items, X, Qe, per, name)
        else:
            todo = [a for a in ARMS if (name, "perfect", a, "ndcg") not in per]
            if (name, "reach") not in per:  # spaces cached before the reach measure existed
                rs = [reach(D, it, X, Qe) for it in items]
                for k in rs[0]:
                    per[(name, k)] = [r[k] for r in rs]
            elif not todo:
                continue
            if todo:
                measure(D, items, X, Qe, per, name, arms=todo)
        print(f"   {task} {name} done", flush=True)
        cache.write_bytes(pickle.dumps(per))
    for name, base in D["folds"].items():
        todo = [a for a in ARMS if (name, "perfect", a, "ndcg") not in per] if (name, "coh") in per else None
        if todo == []:
            continue
        part = {}  # one fold per gold group; reassembled in item order
        for h in range(D["ngroups"]):
            idx = np.flatnonzero(D["gidx"] == h)
            Xh, Qh = lda_space(D, base, h)
            sub = {}
            measure(D, [items[j] for j in idx], Xh, Qh, sub, name, arms=todo)
            for k, v in sub.items():
                part.setdefault(k, {}).update(zip(idx.tolist(), v))
            F._SPACE.clear()  # caches are keyed by id(array); fold arrays are freed and ids reused
            S._PHI.pop((id(Xh), id(Qh), 1.0), None)
            S._PHI.pop((id(Xh), id(Qh), None), None)
        for k, v in part.items():
            per[k] = [v[j] for j in range(len(items))]
        print(f"   {task} {name} done", flush=True)
        cache.write_bytes(pickle.dumps(per))
    names_all = list(D["spaces"]) + list(D["folds"])

    summ = {"task": task, "queries": len(items), "groups": D["ngroups"], "spaces": {}}
    lines = [f"== {task}: {len(items)} queries, {D['ngroups']} gold groups, {D['NF'].sum()} non-filler docs of "
             f"{D['N']}; 95% CIs resample groups; gw = group-weighted mean"]
    if task == "math":
        test = set(read_json(ROOT / "archive" / "rerank" / "split.json")["test"])
        tq = [j for j, it in enumerate(items) if it["qid"] in test]
        lines.append("   check, first-stage test-split nDCG@10 (docs/sketch_control.md: qwen-baseline .1168, "
                     "obliq-baseline .1448, qwen-problem .1296, obliq-problem .1612, qwen-sketch .1537, "
                     "obliq-sketch .1937): "
                     + ", ".join(f"{n} {np.mean([per[(n, 'first', 'ndcg')][j] for j in tq]):.4f}"
                                 for n in MATH_SPACES))
    lines.append(f"\n   {'space':20s} {'cohesion':22s} {'cohesion non-filler':22s} {'reach (centroid of 3)':22s} "
                 f"{'reach (q + 2 centroid)':22s} {'first stage':22s}")
    for name in names_all:
        c, cn, re, rq, f = (cl(D, per[k], rng) for k in ((name, "coh"), (name, "coh_nf"), (name, "reach"),
                                                          (name, "reach_q"), (name, "first", "ndcg")))
        summ["spaces"][name] = {"coh": c, "coh_nf": cn, "reach": re, "reach_q": rq, "first": f}
        lines.append(f"   {name:20s} {fmt(c):22s} {fmt(cn):22s} {fmt(re):22s} {fmt(rq):22s} {fmt(f):22s}")
    for model in D["verifiers"]:
        lines.append(f"\n== verifier {model}: nDCG@10 | gains over the cascade, full [CI]: robust (pre-registered), "
                     "robust without CSLS (post hoc), frozen loop | robust-nohub gain non-filler only | "
                     "gold found: cascade / robust-nohub")
        for name in names_all:
            g = lambda a, k="ndcg": per[(name, model, a, k)]
            rec = {a: float(np.mean(g(a))) for a in ARMS}
            for a in GAIN_ARMS:
                rec[f"gain_{a}"] = cl(D, np.subtract(g(a), g("cascade")), rng)
            rec["gain"] = rec["gain_robust"]
            rec["gain_nf_nohub"] = cl(D, np.subtract(g("robust-nohub", "ndcg_nf"), g("cascade", "ndcg_nf")), rng)
            rec["found"] = {a: float(np.mean(g(a, "found"))) for a in ARMS}
            summ["spaces"][name][model] = rec
            lines.append(f"   {name:20s} cas {rec['cascade']:.3f} rob {rec['robust']:.3f} nohub {rec['robust-nohub']:.3f} "
                         f"loop {rec['loop']:.3f} | " + " ".join(fmt(rec[f"gain_{a}"], True) for a in GAIN_ARMS)
                         + f" | {fmt(rec['gain_nf_nohub'], True)} | {rec['found']['cascade']:.2f} / "
                         f"{rec['found']['robust-nohub']:.2f}")
        # per query: gain on cohesion and first stage, standardized within task, space fixed effects
        names = [n for n in names_all if not n.startswith("oracle")]
        y = np.concatenate([np.subtract(per[(n, model, "robust", "ndcg")], per[(n, model, "cascade", "ndcg")])
                            for n in names])  # pre-registered outcome
        c = np.concatenate([per[(n, "coh")] for n in names])
        f = np.concatenate([per[(n, "first", "ndcg")] for n in names])
        fe = np.kron(np.eye(len(names)), np.ones((len(items), 1)))
        ok = np.isfinite(c)
        y, c, f, fe = y[ok], c[ok], f[ok], fe[ok]
        Z = np.column_stack([(c - c.mean()) / c.std(), (f - f.mean()) / f.std(), fe])
        beta = np.linalg.lstsq(Z, y, rcond=None)[0]
        gq = np.tile(D["gidx"], len(names))[ok]
        bs = []
        for _ in range(1000):
            pick = rng.integers(0, D["ngroups"], D["ngroups"])
            rows = np.concatenate([np.flatnonzero(gq == p) for p in pick])
            bs.append(np.linalg.lstsq(Z[rows], y[rows], rcond=None)[0][:2])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        summ.setdefault("regression", {})[model] = {"coh": [beta[0], lo[0], hi[0]], "first": [beta[1], lo[1], hi[1]]}
        lines.append(f"   per-query OLS, gain ~ z(cohesion) + z(first stage) + space FE (real spaces): "
                     f"cohesion {beta[0]:+.3f} [{lo[0]:+.3f}, {hi[0]:+.3f}], "
                     f"first stage {beta[1]:+.3f} [{lo[1]:+.3f}, {hi[1]:+.3f}]")
    return summ, lines


def main(tasks):
    out, lines = {}, []
    for task in tasks:
        s, l = run_task(task)
        out[task], lines = s, lines + l + [""]
    if not {"math", "writing"} <= set(out):  # e.g. the synthetic set alone: no cross-task pooling
        stem = "attribute_encoding_" + "_".join(tasks)
        (ROOT / "results" / f"{stem}.txt").write_text("\n".join(lines) + "\n")
        (ROOT / "results" / f"{stem}.json").write_text(json.dumps(out, indent=1, default=float))
        print("\n".join(lines))
        return
    lines.append("== pooled over tasks, real spaces (no oracle): Spearman of each space-level measure vs feedback gain")
    for model in ("perfect", "wnoise"):
        for arm in GAIN_ARMS:
            pts = [(t, n, v, v[model][f"gain_{arm}"][0]) for t in ("math", "writing")
                   for n, v in out[t]["spaces"].items() if not n.startswith("oracle")]
            cells, rec = [], {"n": len(pts)}
            for m in ("coh", "coh_nf", "reach", "reach_q", "first"):
                r, p = spearmanr([x[2][m][0] for x in pts], [x[3] for x in pts])
                rec[m] = (r, p)
                cells.append(f"{m} {r:+.2f} (p {p:.3f})")
            rec["points"] = [(t, n, {m: x[m][0] for m in ("coh", "reach", "reach_q", "first")}, g)
                             for t, n, x, g in pts]
            out.setdefault("pooled", {}).setdefault(model, {})[arm] = rec
            lines.append(f"   {model}, {arm} - cascade, {len(pts)} spaces: " + ", ".join(cells))
    text = "\n".join(lines) + "\n"
    (ROOT / "results" / "attribute_encoding.txt").write_text(text)
    (ROOT / "results" / "attribute_encoding.json").write_text(json.dumps(out, indent=1, default=float))
    print(text)


if __name__ == "__main__":
    import sys
    main(sys.argv[1:] or ["math", "writing"])
