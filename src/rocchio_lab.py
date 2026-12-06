"""Development lab for Rocchio variants of the verifier feedback loop. Synthetic set only (writing_synth2).

Why a separate lab: qac_sim.py's verifier errors are uniform, but the live Sonnet verifier's false alarms
cluster by author. In the pilot (tune split), once Sonnet wrongly accepted one post by another author, it
accepted another post by that same author 70% of the time (28 of 40 pairs), against a 4.2% base rate. It is
confusing one author for another, and Rocchio amplifies that: a false positive pulls the query vector toward
the wrong author's other posts, which Sonnet then also accepts. The uniform model overestimated the live loop.

Noise models (all draws fixed per (seed, query, doc) and per (seed, query, author), shared by every method):
  perfect      gold labels
  uniform      misses fn of gold, accepts fp of all other docs (qac_sim.py)
  confusion    misses fn of gold; for each wrong author, with probability pi it is "confused" with the
               query's author and each of its posts is accepted with probability pc, otherwise with p0.
               Fitted to the pilot's 1,000 tune-split verdicts (fit_noise()).
  confusion-s  as confusion, with pi rising with the wrong author's LUAR similarity to the query.

Query sets:
  tune      the 100 tune-split queries of qac_sim.split()
  extra     800 more queries made exactly as synth_writing.py makes queries, from the 800 authors that have
            no query: the author's first post is the query (banned from its results), gold its other 9 posts.
            Their authors are disjoint from the eval split's.
  tunex     tune + extra: 900 queries, the selection set
  eval      the 100 eval-split queries: never used for selection, scored once at the end

    OBLIQ_TASK=writing_synth2 python rocchio_lab.py fit-noise
    OBLIQ_TASK=writing_synth2 python rocchio_lab.py check        # lab == qac_sim.py; noise model vs the live eval run
    OBLIQ_TASK=writing_synth2 python rocchio_lab.py sweep        # variants on tunex
"""
import argparse
import itertools
import json
import time
import zlib

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

import qac_sim as S
from common import ROOT, is_synthetic, load, load_embeddings, load_qrels, read_jsonl, runs_dir, write_json

assert is_synthetic(), "rocchio_lab.py reads gold labels: synthetic set only"
OUT = runs_dir() / "rocchio_lab"
BUDGET = 50

# ---------------------------------------------------------------- data


class Data:
    def __init__(self):
        corpus, queries, excluded = load()
        self.ids = [d["_id"] for d in corpus]
        pos = {d: i for i, d in enumerate(self.ids)}
        self.author = np.array([(int(d) - 1) // 10 for d in self.ids])  # synth_writing.py numbers each author's 10 posts consecutively
        X, Qe = load_embeddings("luar")
        self.X_raw, self.Qe_raw = X, Qe
        _, items = S.gold_items(corpus, queries, excluded, load_qrels(S.QRELS))
        tune, ev = S.split(items)
        mk = lambda it, qvec: {"qid": it["qid"], "q": qvec, "gold": np.array(sorted(it["gold"])),  # noqa: E731
                               "ban": it["ban"], "qauthor": int(self.author[it["ban"][0]])}
        self.sets = {"tune": [mk(it, Qe[it["qi"]]) for it in tune], "eval": [mk(it, Qe[it["qi"]]) for it in ev]}
        qa = {int(self.author[pos[excluded[q["_id"]][0]]]) for q in queries}
        extra = []
        for a in sorted(set(range(self.author.max() + 1)) - qa):
            docs = sorted(np.flatnonzero(self.author == a), key=lambda i: int(self.ids[i]))
            extra.append({"qid": f"x{a:04d}", "q": X[docs[0]], "gold": np.array(sorted(docs[1:])),
                          "ban": np.array([docs[0]]), "qauthor": a})
        self.sets["extra"] = extra
        self.sets["tunex"] = self.sets["tune"] + extra
        self._rep = {}

    def rep(self, alpha):
        """(P, centering-or-whitening transform of a query vector) as in qac_sim.transform."""
        if alpha not in self._rep:
            P, _ = S.transform(self.X_raw, self.Qe_raw, alpha)
            if alpha is None:
                f = lambda v: v / np.linalg.norm(v)  # noqa: E731
            else:
                mu = self.X_raw.mean(0, dtype=np.float64)
                C = np.cov(self.X_raw - mu, rowvar=False)
                C = (1 - alpha) * C + alpha * np.trace(C) / C.shape[0] * np.eye(C.shape[0])
                w, V = np.linalg.eigh(C)
                W = (V / np.sqrt(w)) @ V.T
                f = lambda v, mu=mu, W=W: (lambda u: (u / np.linalg.norm(u)).astype(np.float32))((v - mu) @ W)  # noqa: E731
            self._rep[alpha] = (P, f)
        return self._rep[alpha]

    def space(self, cfg):
        """(doc matrix, query vector function item -> vector) for cfg's representation.

        style_w > 0 appends Style-Embedding (embed.py style), centered and weighted, so that a dot product is
        (cos_LUAR + style_w * cos_Style) / (1 + style_w). Queries use their snippet's doc row for the style part."""
        alpha, ws = cfg["alpha"], cfg.get("style_w", 0.0)
        P, f = self.rep(alpha)
        if not ws:
            return P, lambda it: f(it["q"])
        key = ("style", alpha, ws)
        if key not in self._rep:
            Xs, _ = load_embeddings("style")
            Ps = Xs - Xs.mean(0) if alpha is not None else Xs
            Ps = Ps / np.linalg.norm(Ps, axis=1, keepdims=True)
            Pc = np.hstack([P, np.sqrt(ws) * Ps]).astype(np.float32) / np.sqrt(1 + ws)
            self._rep[key] = (Pc, lambda it, f=f, Ps=Ps: np.hstack([f(it["q"]), np.sqrt(ws) * Ps[it["ban"][0]]]).astype(np.float32) / np.sqrt(1 + ws))
        return self._rep[key]

    def hub_term(self, cfg):
        """Per-doc hubness correction subtracted from every score: CSLS (mean cosine to the k nearest docs)
        or z-norm (mean cosine to all docs; scores are also divided by each doc's spread)."""
        if not cfg["hub_k"]:
            return 0.0, 1.0
        key = ("hubterm", cfg["alpha"], cfg.get("style_w", 0.0), cfg["hub_k"], cfg.get("hub_mode", "knn"))
        if key not in self._rep:
            P, _ = self.space(cfg)
            if cfg.get("hub_mode", "knn") == "znorm":
                m = np.zeros(len(P)); sq = np.zeros(len(P))
                for i in range(0, len(P), 1000):
                    Sb = P[i:i + 1000] @ P.T
                    m += Sb.sum(0); sq += (Sb ** 2).sum(0)
                mu = m / len(P); sd = np.sqrt(sq / len(P) - mu ** 2)
                self._rep[key] = (mu.astype(np.float32), (sd / sd.mean()).astype(np.float32))
            else:
                self._rep[key] = (self.hub_knn(P, cfg["hub_k"]), 1.0)
        return self._rep[key]

    @staticmethod
    def hub_knn(P, k):
        r = np.empty(len(P), np.float32)
        for i in range(0, len(P), 1000):
            Sb = P[i:i + 1000] @ P.T
            Sb[np.arange(len(Sb)), np.arange(i, i + len(Sb))] = -np.inf
            r[i:i + 1000] = np.partition(Sb, -k, axis=1)[:, -k:].mean(1)
        return r

    def hub(self, alpha, k):
        """Mean cosine of each doc to its k nearest other docs (CSLS hubness term), cached."""
        key = ("hub", alpha, k)
        if key not in self._rep:
            P, _ = self.rep(alpha)
            r = np.empty(len(P), np.float32)
            for i in range(0, len(P), 1000):
                Sb = P[i:i + 1000] @ P.T
                Sb[np.arange(len(Sb)), np.arange(i, i + len(Sb))] = -np.inf
                r[i:i + 1000] = np.sort(np.partition(Sb, -k, axis=1)[:, -k:], axis=1).mean(1)
            self._rep[key] = r
        return self._rep[key]


# ---------------------------------------------------------------- verifier noise

NOISE_FILE = ROOT / "results" / "rocchio_lab_noise.json"


def fit_noise(D):
    """Fit the confusion mixture on the pilot's tune-split verdicts (the only live verdicts used for design)."""
    recs = read_jsonl(runs_dir() / "qac_live_tune.jsonl")
    tq = {it["qid"]: it for it in D.sets["tune"]}
    pos = {d: i for i, d in enumerate(D.ids)}
    P, f = D.rep(None)
    cent = np.stack([P[D.author == a].mean(0) for a in range(D.author.max() + 1)])
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    groups, gold_y = {}, []
    for r in recs:
        it = tq[r["qid"]]
        for d, y in zip(r["docs"], r["verdicts"]):
            a = int(D.author[pos[d]])
            if a == it["qauthor"]:
                gold_y.append(y)
            else:
                groups.setdefault((r["qid"], a), []).append(y)
    keys = list(groups)
    n = np.array([len(groups[k]) for k in keys])
    k = np.array([sum(groups[k]) for k in keys])
    s = np.array([float(f(tq[q]["q"]) @ cent[a]) for q, a in keys])
    mu, sd = s.mean(), s.std()

    def nll(th, slope):
        p0, pc = expit(th[0]), expit(th[1])
        pi = expit(th[2] + (th[3] * (s - mu) / sd if slope else 0.0))
        l1 = np.log(pi) + k * np.log(pc) + (n - k) * np.log1p(-pc)
        l0 = np.log1p(-pi) + k * np.log(p0) + (n - k) * np.log1p(-p0)
        return -np.logaddexp(l1, l0).sum()

    out = {"source": "runs/writing_synth2/qac_live_tune.jsonl (pilot: 20 tune queries, LUAR top 50)",
           "judgments": int(n.sum() + len(gold_y)), "gold_judged": len(gold_y),
           "miss": 1 - float(np.mean(gold_y)), "false_alarm": float(k.sum() / n.sum())}
    for name, slope in (("confusion", False), ("confusion-s", True)):
        r = minimize(nll, np.array([-5.0, 0.0, -3.0, 0.0]), args=(slope,), method="Nelder-Mead",
                     options={"maxiter": 40000, "xatol": 1e-7, "fatol": 1e-9})
        th = r.x
        out[name] = {"p0": float(expit(th[0])), "pc": float(expit(th[1])), "pi_logit": float(th[2]),
                     "pi_slope": float(th[3]) if slope else 0.0, "sim_mean": float(mu), "sim_sd": float(sd),
                     "nll": float(r.fun)}
    # within-author dependence of false alarms, for the record
    pairs = [(v[i], v[j]) for v in groups.values() for i in range(len(v)) for j in range(len(v)) if i != j]
    out["p_fa_given_same_author_fa"] = sum(a and b for a, b in pairs) / max(1, sum(a for a, _ in pairs))
    NOISE_FILE.write_text(json.dumps(out, indent=1) + "\n")
    return out


class Noise:
    """Verdicts for one (model, seed). verdicts(qn, item, docs) -> 0/1 array."""

    def __init__(self, D, model, seed=0, params=None):
        self.D, self.model, self.seed = D, model, seed
        self.p = params or (json.loads(NOISE_FILE.read_text()) if NOISE_FILE.exists() else fit_noise(D))
        self.cache, self.asked, self.hits = {}, 0, 0
        if model == "hybrid":  # live verdicts from the synthetic eval run where they exist, else confusion draws
            for r in read_jsonl(runs_dir() / "qac_live_eval.jsonl"):
                self.cache.update({(r["qid"], d): y for d, y in zip(r["docs"], r["verdicts"])})
            self.model = model = "confusion"
            self.hybrid = True
        else:
            self.hybrid = False
        if model.startswith("confusion"):
            P, f = D.rep(None)
            c = np.stack([P[D.author == a].mean(0) for a in range(D.author.max() + 1)])
            self.cent, self.f = c / np.linalg.norm(c, axis=1, keepdims=True), f
        self._q = {}

    def _draws(self, qn, it):
        if qn not in self._q:
            rng = np.random.default_rng([self.seed, qn, 17])
            u = rng.random(len(self.D.ids))
            ua = rng.random(len(self.cent)) if self.model.startswith("confusion") else None
            conf = None
            if ua is not None:
                m = self.p[self.model]
                z = (self.cent @ self.f(it["q"]) - m["sim_mean"]) / m["sim_sd"]
                conf = ua < expit(m["pi_logit"] + m["pi_slope"] * z)
            self._q = {qn: (u, conf)}  # one query at a time
        return self._q[qn]

    def verdicts(self, qn, it, docs):
        docs = np.asarray(docs)
        g = np.isin(docs, it["gold"])
        if self.model == "perfect":
            return g.astype(int)
        u, conf = self._draws(qn, it)
        y_gold = u[docs] >= self.p["miss"]
        if self.model == "uniform":
            y_non = u[docs] < self.p["false_alarm"]
        else:
            m = self.p[self.model]
            pa = np.where(conf[self.D.author[docs]], m["pc"], m["p0"])
            y_non = u[docs] < pa
        y = np.where(g, y_gold, y_non).astype(int)
        if self.hybrid:
            for j, d in enumerate(docs):
                c = self.cache.get((it["qid"], self.D.ids[d]))
                self.asked += 1
                if c is not None:
                    y[j], self.hits = c, self.hits + 1
        return y


# ---------------------------------------------------------------- the generalized loop

BASE = {"method": "rocchio", "alpha": 1.0, "beta": 2.0, "gamma": 1.0, "schedule": (25, 25),
        "pos": "mean", "tau": 0.05, "shrink": 0.0, "neg": "mean", "hard": 0, "prf_k": 0, "prf_w": 0.0,
        "hub_k": 0, "hub_w": 0.0, "order": "score"}
FROZEN = dict(BASE)  # results/qac_live_writing_FROZEN.md: rocchio, alpha 1.0, beta 2, gamma 1, 2 x 25
CASCADE = dict(BASE, method="cascade", alpha=None)


def loo_consistency(Pp, q):
    """For each positive, cosine to the normalized mean of the query and the other positives."""
    n = len(Pp)
    tot = Pp.sum(0) + q
    others = (tot[None, :] - Pp)
    others /= np.linalg.norm(others, axis=1, keepdims=True)
    return (Pp * others).sum(1)


def run_query(D, cfg, it, qn, noise):
    """Returns (ranking top 100 as row indices, judged docs in order, verdicts)."""
    P, qf = D.space(cfg)
    q = qf(it)
    N = len(P)
    hmu, hsd = D.hub_term(cfg)
    hub = hmu * cfg["hub_w"] if cfg["hub_k"] else 0.0
    s0 = (P @ q - hub) / hsd
    blocked = np.zeros(N, bool)
    blocked[it["ban"]] = True
    prf = None
    if cfg["prf_k"]:  # unverified pseudo-positives: the top first-stage docs, kept until they are judged
        s = s0.copy()
        s[blocked] = -np.inf
        prf = np.argpartition(-s, cfg["prf_k"])[: cfg["prf_k"]]
        s0 = (P @ (q + cfg["prf_w"] * P[prf].mean(0)) - hub) / hsd
    judged, ys = [], []
    score = s0
    for b in cfg["schedule"]:
        s = score.copy()
        s[blocked] = -np.inf
        pick = np.argpartition(-s, b)[:b]
        pick = pick[np.argsort(-s[pick], kind="stable")]
        y = noise.verdicts(qn, it, pick)
        judged += pick.tolist()
        ys += y.tolist()
        blocked[pick] = True
        if cfg["method"] == "cascade":
            continue
        J, Y = np.array(judged), np.array(ys)
        pos, neg = J[Y == 1], J[Y == 0]
        v = q.astype(np.float64).copy()
        if len(pos):
            Pp = P[pos]
            if cfg["pos"] == "loo" and len(pos) > 1:
                c = loo_consistency(Pp.astype(np.float64), q)
                w = np.exp((c - c.max()) / cfg["tau"])
                w /= w.sum()
            else:
                w = np.full(len(pos), 1 / len(pos))
            beta = cfg["beta"] * (len(pos) / (len(pos) + cfg["shrink"]) if cfg["shrink"] else 1.0)
            v += beta * (w @ Pp)
        if len(neg) and cfg["gamma"]:
            Pn = P[neg]
            if cfg["neg"] == "hard" and len(neg) > cfg["hard"]:
                Pn = Pn[np.argsort(-(Pn @ q))[: cfg["hard"]]]
            v -= cfg["gamma"] * Pn.mean(0)
        if prf is not None:
            un = prf[~np.isin(prf, J)]
            if len(un):
                v += cfg["prf_w"] * P[un].mean(0)
        score = (P @ v.astype(np.float32) - hub) / hsd
    J, Y = np.array(judged), np.array(ys)
    pos, neg = J[Y == 1], J[Y == 0]
    key = score.copy()
    if cfg["order"] == "loo" and len(pos) > 1:
        key_pos = loo_consistency(P[pos].astype(np.float64), q)
    else:
        key_pos = score[pos]
    s = score.copy()
    s[blocked] = -np.inf
    top = np.argpartition(-s, 100)[:100]
    unj = top[np.argsort(-s[top], kind="stable")]
    ranking = np.concatenate([pos[np.argsort(-key_pos, kind="stable")], unj])[:100]
    return ranking, J, Y


def metrics(ranking, gold):
    hit = np.isin(ranking[:10], gold)
    dcg = (hit / np.log2(np.arange(2, 12))).sum()
    idcg = (1 / np.log2(np.arange(2, 2 + min(10, len(gold))))).sum()
    return dcg / idcg, np.isin(ranking[:100], gold).sum() / len(gold)


def evaluate(D, cfg, qset, noise_model, seeds=(0,), coverage=None):
    """Per-query nDCG@10, R@100, gold found, precision of verified positives; averaged over noise seeds."""
    items = D.sets[qset]
    out = np.zeros((len(items), 4))
    cfg = dict(cfg, schedule=tuple(cfg["schedule"]))
    for seed in seeds:
        noise = Noise(D, noise_model, seed)
        if coverage is not None:
            coverage.append(noise)
        for qn, it in enumerate(items):
            r, J, Y = run_query(D, cfg, it, zlib.crc32(it["qid"].encode()), noise)  # stable across processes
            nd, rc = metrics(r, it["gold"])
            g = np.isin(J, it["gold"])
            out[qn] += (nd, rc, g.sum() / len(it["gold"]), (g & (Y == 1)).sum() / max(1, Y.sum()))
    return out / len(seeds)


def boot(a, b, n=10000):
    d = a - b
    s = np.random.default_rng(0).choice(d, size=(n, len(d))).mean(1)
    return d.mean(), np.percentile(s, 2.5), np.percentile(s, 97.5)


# ---------------------------------------------------------------- commands

def cmd_fit(a):
    D = Data()
    print(json.dumps(fit_noise(D), indent=1))


def cmd_check(a):
    D = Data()
    ids, X, Qe, tune, ev = S.setup("luar")
    for m, cfg in (("cascade", CASCADE), ("rocchio", FROZEN)):
        res = S.simulate(m, {"alpha": cfg["alpha"], "beta": cfg["beta"], "gamma": cfg["gamma"]} if m == "rocchio" else {"alpha": None},
                         ev, ids, X, Qe, True)
        ref = np.array([v[1][0] for v in res.values()])  # nDCG@10 after 2 rounds of 25 (budget 50)
        lab = evaluate(D, cfg, "eval", "perfect")[:, 0]
        print(f"   perfect verifier, eval, {m:8s}: qac_sim {ref.mean():.4f}  lab {lab.mean():.4f}  max |diff| {np.abs(ref - lab).max():.2e}")
    print("\n   noise model vs the live synthetic eval run (cascade 0.410, frozen loop 0.479; used to validate, not fit):")
    for nm in ("uniform", "confusion", "confusion-s"):
        c = evaluate(D, CASCADE, "eval", nm, seeds=range(20))
        l = evaluate(D, FROZEN, "eval", nm, seeds=range(20))
        print(f"   {nm:12s} cascade {c[:, 0].mean():.3f}  loop {l[:, 0].mean():.3f}  diff {l[:, 0].mean() - c[:, 0].mean():+.3f}"
              f"  | precision of verified yes: cascade {c[:, 3].mean():.1%}, loop {l[:, 3].mean():.1%}")


def grid(spec):
    keys = list(spec)
    for vals in itertools.product(*spec.values()):
        yield dict(zip(keys, vals))


def cmd_grid(a):
    """Every combination of --spec (JSON: key -> list of values) on top of --base (JSON), vs the frozen loop."""
    D = Data()
    OUT.mkdir(parents=True, exist_ok=True)
    base_cfg = dict(FROZEN, **json.loads(a.base))
    spec = {k: [tuple(x) if isinstance(x, list) else x for x in v] for k, v in json.loads(a.spec).items()}
    seeds = range(a.seeds)
    ref = {nm: evaluate(D, FROZEN, a.qset, nm, seeds) for nm in a.noise}
    rows = []
    for delta in grid(spec):
        cfg = dict(base_cfg, **delta)
        row, line = {"cfg": {k: cfg[k] for k in cfg}}, f"   {json.dumps(delta):80s}"
        for nm in a.noise:
            r = evaluate(D, cfg, a.qset, nm, seeds)
            d, lo, hi = boot(r[:, 0], ref[nm][:, 0])
            row[nm] = {"ndcg": r[:, 0].mean(), "found": r[:, 2].mean(), "prec": r[:, 3].mean(), "d": d, "lo": lo, "hi": hi}
            line += f" | {nm[:9]:9s} {r[:, 0].mean():.3f} ({d:+.3f} [{lo:+.3f},{hi:+.3f}]) found {r[:, 2].mean():.3f}"
        rows.append(row)
        print(line, flush=True)
    rows.sort(key=lambda r: -r[a.noise[0]]["ndcg"])
    print("\n   best 8 under", a.noise[0])
    for r in rows[:8]:
        print("   ", {k: r["cfg"][k] for k in spec}, {nm: round(r[nm]["ndcg"], 4) for nm in a.noise})
    write_json(rows, OUT / f"grid_{a.tag}.json")


def cmd_final_eval(a):
    """Score a chosen config ONCE on the 100 eval-split queries: never used for selection."""
    D = Data()
    cfg = dict(FROZEN, **json.loads(a.base))
    print(f"== Eval split ({len(D.sets['eval'])} queries), budget {sum(cfg['schedule'])}: candidate {json.dumps(json.loads(a.base))}")
    print("   (live run on these queries in November: cascade 0.410, frozen loop 0.479)")
    for nm, seeds in (("perfect", (0,)), ("uniform", range(20)), ("confusion", range(20)), ("confusion-s", range(20)),
                      ("hybrid", range(20))):
        cov = []
        c = evaluate(D, CASCADE, "eval", nm, seeds)
        f = evaluate(D, FROZEN, "eval", nm, seeds)
        n = evaluate(D, cfg, "eval", nm, seeds, coverage=cov)
        d, lo, hi = boot(n[:, 0], f[:, 0])
        extra = ""
        if nm == "hybrid":
            extra = f"; {sum(x.hits for x in cov) / sum(x.asked for x in cov):.0%} of the candidate's verdicts are live Sonnet verdicts"
        print(f"   {nm:12s} cascade {c[:, 0].mean():.3f} | frozen loop {f[:, 0].mean():.3f} | candidate {n[:, 0].mean():.3f}"
              f"  candidate - frozen {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  better on {(n[:, 0] > f[:, 0]).sum()}, worse on "
              f"{(n[:, 0] < f[:, 0]).sum()}; found {f[:, 2].mean():.3f} -> {n[:, 2].mean():.3f}{extra}", flush=True)


def cmd_budget(a):
    """nDCG@10 by budget for the frozen loop and the candidate, on the selection set (descriptive)."""
    D = Data()
    cfg = dict(FROZEN, **json.loads(a.base))
    for b in (25, 50, 75, 100):
        sch = lambda c: tuple([25] * (b // 25)) if tuple(c["schedule"]) == (25, 25) else tuple(c["schedule"])  # noqa: E731
        f = evaluate(D, dict(FROZEN, schedule=sch(FROZEN)), a.qset, "confusion", range(a.seeds))
        n = evaluate(D, dict(cfg, schedule=sch(cfg)), a.qset, "confusion", range(a.seeds))
        k = evaluate(D, dict(CASCADE, schedule=tuple([25] * (b // 25))), a.qset, "confusion", range(a.seeds))
        print(f"   budget {b:3d}: cascade {k[:, 0].mean():.3f} | frozen loop {f[:, 0].mean():.3f} | candidate {n[:, 0].mean():.3f}", flush=True)


def cmd_sweep(a):
    D = Data()
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = range(a.seeds)
    t0 = time.time()
    base = {nm: evaluate(D, FROZEN, a.qset, nm, seeds) for nm in a.noise}
    rows = []
    families = {
        "hyper": grid({"alpha": [None, 1.0], "beta": [1.0, 1.5, 2.0, 3.0, 4.0, 6.0], "gamma": [0.0, 0.5, 1.0, 2.0]}),
        "schedule": grid({"schedule": [(25, 25), (10, 40), (15, 35), (35, 15), (10, 15, 25), (10, 20, 20),
                                       (10, 10, 10, 10, 10), (5, 5, 10, 10, 20), (5, 10, 15, 20)]}),
        "shrink": grid({"shrink": [0.5, 1.0, 2.0, 4.0]}),
        "pos-loo": grid({"pos": ["loo"], "tau": [0.01, 0.02, 0.05, 0.1]}),
        "order-loo": grid({"order": ["loo"]}),
        "hard-neg": grid({"neg": ["hard"], "hard": [3, 5, 10], "gamma": [1.0, 2.0]}),
        "prf": grid({"prf_k": [3, 5, 10], "prf_w": [0.25, 0.5, 1.0]}),
        "hub": grid({"hub_k": [10, 50], "hub_w": [0.25, 0.5, 1.0]}),
    }
    for fam in a.families:
        for delta in families[fam]:
            cfg = dict(FROZEN, **delta)
            line = f"   {fam:9s} {json.dumps(delta):70s}"
            row = {"family": fam, "delta": delta}
            for nm in a.noise:
                r = evaluate(D, cfg, a.qset, nm, seeds)
                d, lo, hi = boot(r[:, 0], base[nm][:, 0])
                row[nm] = {"ndcg": r[:, 0].mean(), "found": r[:, 2].mean(), "prec": r[:, 3].mean(), "d": d, "lo": lo, "hi": hi}
                line += f" | {nm[:9]:9s} {r[:, 0].mean():.3f} ({d:+.3f} [{lo:+.3f},{hi:+.3f}]) found {r[:, 2].mean():.3f}"
            rows.append(row)
            print(line, flush=True)
    for nm in a.noise:
        print(f"   frozen rocchio under {nm}: nDCG@10 {base[nm][:, 0].mean():.3f}, found {base[nm][:, 2].mean():.3f}, "
              f"precision {base[nm][:, 3].mean():.3f}")
    write_json(rows, OUT / f"sweep_{a.qset}_{'-'.join(a.families)}.json")
    print(f"   {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- verifier-quality curve (descriptive, no selection)

CURVE_SCALES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
CURVE_GRID = (0.0, 1.0, 2.0, 4.0, 8.0)
RANDOM_ACCEPT = 0.04  # uninformative endpoint: every doc accepted with this probability, gold or not


def scaled_noise(miss_x, fa_x):
    """Sonnet's fitted confusion model with its miss rate scaled by miss_x and its false alarms by fa_x.

    fa_x scales both the base false-alarm rate p0 and the probability pi that a wrong author is confused with
    the query's author; pc (acceptance of a confused author's posts) stays at its fitted value. x = 1 is the
    fitted Sonnet verifier, 0 is error-free, larger is weaker."""
    from scipy.special import logit
    p = json.loads(NOISE_FILE.read_text())
    m = p["confusion"]
    pi = min(1.0, fa_x * float(expit(m["pi_logit"])))
    return {"miss": min(1.0, miss_x * p["miss"]), "false_alarm": min(1.0, fa_x * p["false_alarm"]),
            "confusion": dict(m, p0=min(1.0, fa_x * m["p0"]), pi_logit=float(logit(pi)), pi_slope=0.0)}


def curve_arms():
    import feedback as F
    return {"cascade": CASCADE, "loop": FROZEN, "robust": dict(FROZEN, **F.CANDIDATE_B)}


def curve_point(D, qset, seeds, miss_x, fa_x, random_accept=None):
    """Per arm, per query (averaged over seeds): nDCG@10, R@100, gold judged, gold accepted, other judged,
    other accepted. Draws are shared across arms and across scales (common random numbers)."""
    if random_accept is None:
        model, params = "confusion", scaled_noise(miss_x, fa_x)
    else:
        model, params = "uniform", {"miss": 1 - random_accept, "false_alarm": random_accept}
    items = D.sets[qset]
    out = {}
    for arm, cfg in curve_arms().items():
        cfg = dict(cfg, schedule=tuple(cfg["schedule"]))
        r = np.zeros((len(items), 6))
        for seed in seeds:
            noise = Noise(D, model, seed, params=params)
            for qn, it in enumerate(items):
                rk, J, Y = run_query(D, cfg, it, zlib.crc32(it["qid"].encode()), noise)
                nd, rc = metrics(rk, it["gold"])
                g = np.isin(J, it["gold"])
                r[qn] += (nd, rc, g.sum(), (g & (Y == 1)).sum(), (~g).sum(), (~g & (Y == 1)).sum())
        out[arm] = r / len(seeds)
    return out


def luar_alone(D, qset):
    P, qf = D.space(CASCADE)
    r = []
    for it in D.sets[qset]:
        s = P @ qf(it)
        s[it["ban"]] = -np.inf
        top = np.argpartition(-s, 100)[:100]
        r.append(metrics(top[np.argsort(-s[top], kind="stable")], it["gold"]))
    return np.array(r)


def _curve_job(args):
    qset, seeds, miss_x, fa_x, ra = args
    return args, curve_point(_CURVE_D, qset, seeds, miss_x, fa_x, ra)


def cmd_curve(a):
    """nDCG@10 of cascade, frozen loop and robust Rocchio as the simulated verifier gets better or worse.

    Descriptive only: no configuration is chosen from it. Scored on the eval split (never used for selection;
    20 seeds) and on the 900-query selection set (3 seeds; robust Rocchio was chosen there at scale 1, so its
    numbers near scale 1 favour it). Also a miss x false-alarm grid on the eval split, so a real verifier can be
    placed by its measured error rates on the cascade's candidates."""
    global _CURVE_D
    import multiprocessing as mp
    _CURVE_D = D = Data()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [("eval", tuple(range(20)), x, x, None) for x in CURVE_SCALES]
    jobs += [("tunex", tuple(range(3)), x, x, None) for x in CURVE_SCALES]
    jobs += [("eval", tuple(range(20)), 0.0, 0.0, RANDOM_ACCEPT), ("tunex", tuple(range(3)), 0.0, 0.0, RANDOM_ACCEPT)]
    jobs += [("eval", tuple(range(10)), mx, fx, None) for mx in CURVE_GRID for fx in CURVE_GRID if mx != fx]
    t0 = time.time()
    res = {}
    with mp.get_context("fork").Pool(a.procs) as pool:
        for k, (args, r) in enumerate(pool.imap_unordered(_curve_job, jobs), 1):
            res[args] = r
            print(f"   {k}/{len(jobs)} {args[0]} miss x{args[2]} fa x{args[3]} random {args[4]}  {time.time() - t0:.0f}s", flush=True)
    rows = []
    for (qset, seeds, mx, fx, ra), r in res.items():
        row = {"qset": qset, "seeds": len(seeds), "miss_x": mx, "fa_x": fx, "random_accept": ra}
        for arm, v in r.items():
            row[arm] = {"ndcg": float(v[:, 0].mean()), "r100": float(v[:, 1].mean()),
                        "miss": float(1 - v[:, 3].sum() / max(1e-9, v[:, 2].sum())),
                        "fa": float(v[:, 5].sum() / max(1e-9, v[:, 4].sum())),
                        "accepted": float((v[:, 3] + v[:, 5]).mean()),
                        "precision": float(v[:, 3].sum() / max(1e-9, (v[:, 3] + v[:, 5]).sum())),
                        "per_query_ndcg": v[:, 0].round(5).tolist()}
        for x, y in (("robust", "cascade"), ("loop", "cascade"), ("robust", "loop")):
            d, lo, hi = boot(r[x][:, 0], r[y][:, 0])
            row[f"{x}-{y}"] = {"d": d, "lo": lo, "hi": hi}
        rows.append(row)
    rows.sort(key=lambda w: (w["qset"], w["random_accept"] is not None, w["miss_x"] != w["fa_x"], w["miss_x"], w["fa_x"]))
    luar = {q: luar_alone(D, q)[:, 0].mean() for q in ("eval", "tunex")}
    write_json({"luar_alone_ndcg": luar, "noise_file": str(NOISE_FILE.relative_to(ROOT)), "rows": rows},
               OUT / "verifier_curve.json")
    for qset in ("eval", "tunex"):
        print(f"\n== {qset}: LUAR alone {luar[qset]:.3f}")
        for w in rows:
            if w["qset"] != qset:
                continue
            tag = f"random {w['random_accept']}" if w["random_accept"] is not None else f"miss x{w['miss_x']:<4} fa x{w['fa_x']:<4}"
            c = w["cascade"]
            print(f"   {tag:22s} cascade {c['ndcg']:.3f} loop {w['loop']['ndcg']:.3f} robust {w['robust']['ndcg']:.3f}"
                  f" | robust-cascade {w['robust-cascade']['d']:+.3f} [{w['robust-cascade']['lo']:+.3f},{w['robust-cascade']['hi']:+.3f}]"
                  f" robust-loop {w['robust-loop']['d']:+.3f} [{w['robust-loop']['lo']:+.3f},{w['robust-loop']['hi']:+.3f}]"
                  f" | cascade cands: miss {c['miss']:.1%} fa {c['fa']:.1%}")
    print(f"   {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fit-noise", "check", "sweep", "grid", "final-eval", "budget", "curve"])
    ap.add_argument("--procs", type=int, default=8, help="curve: worker processes")
    ap.add_argument("--base", default="{}", help="grid: JSON overrides of the frozen config")
    ap.add_argument("--spec", default="{}", help="grid: JSON key -> list of values")
    ap.add_argument("--tag", default="grid")
    ap.add_argument("--qset", default="tunex", choices=["tune", "tunex", "extra"])
    ap.add_argument("--noise", nargs="+", default=["confusion", "uniform"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--families", nargs="+", default=["hyper", "schedule", "shrink", "pos-loo", "order-loo",
                                                       "hard-neg", "prf", "hub"])
    a = ap.parse_args()
    {"fit-noise": cmd_fit, "check": cmd_check, "sweep": cmd_sweep, "grid": cmd_grid, "final-eval": cmd_final_eval,
     "budget": cmd_budget, "curve": cmd_curve}[a.cmd](a)
