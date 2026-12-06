"""The verifier feedback loop, simulated: a gold-label verifier with optional noise. Synthetic set only.

"QaC" (query-as-classifier) is the framing the project started from: treat each query as a classifier learned
at query time from the verifier's verdicts. Rocchio feedback is the rule the live runs use (qac_live.py).

The verifier is simulated from gold labels, so this script refuses any task that is not a synthetic
set; the real queries are never loaded. The methods never read gold directly: an Oracle returns
labels only for the documents a method asks it to verify, and enforces the budget.

Every method spends the same verifier budget, in batches of B=25 (one listwise call each):
  cascade   verify the first stage's top 25*r (what the current system does)
  rocchio   loop: query vector + beta*mean(verified positives) - gamma*mean(verified negatives)
  nearest   loop: z(prior score) + eta * z(max cosine to the query or any verified positive)
  logistic  loop: per-query logistic regression on [prior score, 1, representation]; positives are
            verified positives (plus the query itself when it is a document), negatives are verified
            negatives plus U random unlabeled documents (positive-unlabeled learning); weights are
            pulled toward the prior (a=1 on the prior score, 0 on the representation)
  thompson  logistic, but each batch is the top unseen document under each of B posterior samples
            (Laplace approximation)
Final ranking for every method: verified positives, then unverified documents by the method's last
score, then verified negatives.

Protocol: queries are split once (seed 0) into tune and eval halves. Each method's hyperparameters
are chosen on tune (mean nDCG@10 at budget 100) and only the chosen configuration is run on eval.
Writing-Style queries are snippets, so the query itself counts as a positive for the learned rules.

    OBLIQ_TASK=writing_synth2 python qac_sim.py              # LUAR-MUD (embed.py luar)
    OBLIQ_TASK=writing_synth2 python qac_sim.py --rep style  # Style-Embedding
"""
import argparse
import json
import time

import numpy as np
from scipy.linalg import cho_factor, solve_triangular
from scipy.optimize import minimize
from scipy.special import expit

from common import (ROOT, TASK, gold_items, is_synthetic, load, load_embeddings, load_qrels, ndcg, recall, runs_dir,
                    write_json)

SYNTH_ONLY = f"{TASK}: the simulated verifier reads gold labels, so only synthetic tasks are allowed"
QRELS = "qrels.tsv"
QUERY_IS_DOC = True  # a Writing-Style query is itself a snippet by the author
B, ROUNDS, U = 25, 4, 1000
SEED = 0
ALPHAS = [None, 1.0, 0.3, 0.1, 0.03, 0.01]  # None = raw vectors; else whitening shrinkage (1.0 = centering only)


# ---------------------------------------------------------------- data and representation

def split(items):
    """The one tune/eval split (seed 0) of the queries with gold; items must be sorted by query id."""
    perm = np.random.default_rng(SEED).permutation(len(items))
    half = len(items) // 2
    return [items[i] for i in sorted(perm[:half])], [items[i] for i in sorted(perm[half:])]


def setup(rep="luar"):
    """Doc ids, doc and query embeddings, and the tune and eval items of the synthetic task."""
    assert is_synthetic(), SYNTH_ONLY
    corpus, queries, excluded = load()
    X, Qe = load_embeddings(rep)
    assert X.shape[0] == len(corpus) and Qe.shape[0] == len(queries), (X.shape, Qe.shape, len(corpus), len(queries))
    ids, items = gold_items(corpus, queries, excluded, load_qrels(QRELS))
    tune, ev = split(items)
    return ids, X, Qe, tune, ev


_PHI = {}  # (id(X), id(Qe), alpha) -> (X, Qe, P, Pq); X and Qe are kept so their ids cannot be reused


def transform(X, Qe, alpha):
    """Rows L2-normalized; alpha=None keeps the encoder's vectors, else whitening with shrinkage alpha."""
    key = (id(X), id(Qe), alpha)
    if key in _PHI:
        return _PHI[key][2:]
    if alpha is None:
        P, Pq = X.astype(np.float64), Qe.astype(np.float64)
    else:
        mu = X.mean(0, dtype=np.float64)
        C = np.cov(X - mu, rowvar=False)
        C = (1 - alpha) * C + alpha * np.trace(C) / C.shape[0] * np.eye(C.shape[0])
        w, V = np.linalg.eigh(C)
        W = (V / np.sqrt(w)) @ V.T
        P, Pq = (X - mu) @ W, (Qe - mu) @ W
    P = P / np.linalg.norm(P, axis=1, keepdims=True)
    Pq = Pq / np.linalg.norm(Pq, axis=1, keepdims=True)
    _PHI[key] = (X, Qe, P.astype(np.float32), Pq.astype(np.float32))
    return _PHI[key][2:]


def zs(v):
    return (v - v.mean()) / v.std()


# ---------------------------------------------------------------- simulated verifier

class Oracle:
    """The only reader of gold. Labels come back only for requested docs; noise is fixed per (query, doc)."""

    def __init__(self, it, N, budget, fn, fp):
        assert is_synthetic(), SYNTH_ONLY
        self.gold, self.budget, self.used = it["gold"], budget, 0
        self.ban = set(it["ban"].tolist())
        self.asked, self.order = set(), []
        self.u = np.random.default_rng([SEED, it["qi"], 99]).random(N) if (fn or fp) else None
        self.fn, self.fp = fn, fp

    def __call__(self, docs):
        docs = [int(d) for d in docs]
        assert len(set(docs)) == len(docs) and not set(docs) & self.asked and not set(docs) & self.ban
        self.used += len(docs)
        assert self.used <= self.budget
        self.asked |= set(docs)
        self.order += docs
        if self.u is None:
            return [int(d in self.gold) for d in docs]
        return [int(self.u[d] >= self.fn) if d in self.gold else int(self.u[d] < self.fp) for d in docs]

    def found(self):
        return len(self.asked & self.gold) / len(self.gold)


# ---------------------------------------------------------------- learners

def fit_logistic(F, y, c, lam, prior, mask, th0):
    s = 2.0 * y - 1.0

    def f(th):
        m = -s * (F @ th)
        d = th - prior
        return c @ np.logaddexp(0.0, m) + 0.5 * lam * (mask * d) @ d, F.T @ (c * expit(m) * -s) + lam * mask * d

    r = minimize(f, th0, jac=True, method="L-BFGS-B", options={"maxiter": 2000})
    return r.x


def top_unseen(score, blocked, k):
    out = []
    for i in np.argsort(-score, kind="stable"):
        if not blocked[i]:
            out.append(int(i))
            if len(out) == k:
                break
    return out


class Run:
    """One method on one query: picks batches, refits, and ranks."""

    def __init__(self, method, hp, it, X, Qe, query_is_doc):
        self.m, self.hp, self.it = method, hp, it
        self.P, Pq = transform(X, Qe, hp.get("alpha"))
        self.pq = Pq[it["qi"]]
        self.sm = float(np.sqrt(self.P.shape[1]))
        p = self.P @ self.pq
        self.mu0, self.sd0 = float(p.mean()), float(p.std())
        self.f0 = (p - self.mu0) / self.sd0
        self.qdoc = query_is_doc
        N = len(self.f0)
        self.blocked = np.zeros(N, bool)
        self.blocked[it["ban"]] = True
        self.lab = {}
        self.score = self.f0.copy()
        rng = np.random.default_rng([SEED, it["qi"]])
        cand = np.flatnonzero(~self.blocked)
        self.unl = rng.choice(cand, size=min(U, len(cand)), replace=False)
        self.theta = None

    def pick(self, t):
        if self.m == "thompson" and self.theta is not None:
            return self.thompson(t)
        return top_unseen(self.score, self.blocked, B)

    def observe(self, docs, ys):
        for d, y in zip(docs, ys):
            self.lab[d] = y
            self.blocked[d] = True
        if self.m != "cascade":
            self.refit()

    def refit(self):
        pos = [d for d, y in self.lab.items() if y == 1]
        neg = [d for d, y in self.lab.items() if y == 0]
        P, hp = self.P, self.hp
        if self.m == "rocchio":
            v = self.pq.astype(np.float64).copy()
            if pos:
                v += hp["beta"] * P[pos].mean(0)
            if neg:
                v -= hp["gamma"] * P[neg].mean(0)
            self.score = P @ v
        elif self.m == "nearest":
            anchors = [P[d] for d in pos] + ([self.pq] if self.qdoc else [])
            self.score = self.f0 if not anchors else self.f0 + hp["eta"] * zs((P @ np.array(anchors).T).max(1))
        else:  # logistic / thompson
            unl = [d for d in self.unl if d not in self.lab]
            rows = pos + neg + unl
            # representation features scaled by sqrt(m): unit-norm rows then give ~unit-variance coordinates,
            # so a unit-norm weight moves scores by about one prior standard deviation and lam is comparable
            F = np.column_stack([self.f0[rows], np.ones(len(rows)), P[rows] * self.sm]).astype(np.float64)
            y = np.r_[np.ones(len(pos)), np.zeros(len(neg) + len(unl))]
            cpos = max(1.0, len(neg) / len(pos)) if pos else 1.0
            c = np.r_[np.full(len(pos), cpos), np.ones(len(neg)), np.full(len(unl), hp["cu"])]
            if self.qdoc:
                fq = (float(self.pq @ self.pq) - self.mu0) / self.sd0
                F = np.vstack([np.r_[fq, 1.0, self.pq * self.sm], F])
                y, c = np.r_[1.0, y], np.r_[cpos, c]
            k = F.shape[1]
            prior = np.zeros(k)
            prior[0] = 1.0
            mask = np.ones(k)
            mask[1] = 0.0
            th0 = self.theta if self.theta is not None else prior
            self.theta = fit_logistic(F, y, c, hp["lam"], prior, mask, th0)
            self.F, self.y, self.c, self.mask = F, y, c, mask
            self.score = self.scores(self.theta)

    def scores(self, th):
        return th[0] * self.f0 + th[1] + self.P @ (th[2:] * self.sm).astype(np.float32)

    def thompson(self, t):
        th, F = self.theta, self.F
        p = expit(F @ th)
        H = F.T @ (F * (self.c * p * (1 - p))[:, None]) + self.hp["lam"] * np.diag(self.mask) + 1e-6 * np.eye(len(th))
        L, _ = cho_factor(H, lower=True)
        L = np.tril(L)
        rng = np.random.default_rng([SEED, self.it["qi"], t, 7])
        blocked = self.blocked.copy()
        out = []
        for _ in range(B):
            th_s = th + self.hp["tau"] * solve_triangular(L.T, rng.standard_normal(len(th)), lower=False)
            s = self.scores(th_s)
            s[blocked] = -np.inf
            d = int(np.argmax(s))
            blocked[d] = True
            out.append(d)
        return out

    def ranking(self, ids, k=100):
        """Verified positives, then unverified docs, then verified negatives; each group by score; banned docs dropped."""
        group = np.ones(len(self.score), np.int8)
        for d, y in self.lab.items():
            group[d] = 0 if y == 1 else 2
        group[self.it["ban"]] = 3
        order = np.lexsort((-self.score, group))[:k + len(self.it["ban"])]
        return [ids[i] for i in order if group[i] < 3][:k]


def simulate(method, hp, items, ids, X, Qe, qdoc, fn=0.0, fp=0.0, log=None):
    """Returns per-query metrics after each round: {qid: [(ndcg@10, R@100, found) for r in 1..ROUNDS]}.
    If log is a dict, log[qid] gets the verified doc ids in the order they were verified."""
    out = {}
    for it in items:
        run = Run(method, hp, it, X, Qe, qdoc)
        orc = Oracle(it, len(ids), B * ROUNDS, fn, fp)
        snaps = []
        for t in range(ROUNDS):
            docs = run.pick(t)
            run.observe(docs, orc(docs))
            r = run.ranking(ids)
            snaps.append((ndcg(r, it["rel"]), recall(r, it["rel"], 100), orc.found()))
        out[it["qid"]] = snaps
        if log is not None:
            log[it["qid"]] = [ids[d] for d in orc.order]
    return out


def mean_at(res, r, j=0):
    return float(np.mean([v[r - 1][j] for v in res.values()]))


def boot(a, b, r, n=10000):
    q = sorted(a)
    d = np.array([a[k][r - 1][0] - b[k][r - 1][0] for k in q])
    s = np.random.default_rng(SEED).choice(d, size=(n, len(d))).mean(1)
    return d.mean(), np.percentile(s, 2.5), np.percentile(s, 97.5), int((d > 0).sum()), int((d < 0).sum())


# ---------------------------------------------------------------- experiments

def exp0(items, ids, X, Qe, alphas):
    """Zero labels: the first stage in each representation (raw vs whitened), nDCG@10 / R@100."""
    res = {}
    for al in alphas:
        P, Pq = transform(X, Qe, al)
        nd, rc = [], []
        for it in items:
            s = P @ Pq[it["qi"]]
            s[it["ban"]] = -np.inf
            r = [ids[i] for i in np.argsort(-s, kind="stable")[:100]]
            nd.append(ndcg(r, it["rel"]))
            rc.append(recall(r, it["rel"], 100))
        res[al] = (float(np.mean(nd)), float(np.mean(rc)))
    return res


def exp1(items, ids, X, Qe, qdoc, hp_log, hp_roc, hp_nn):
    """Ceiling with oracle positives: train on half of each query's gold, retrieve the other half."""
    rows = {"prior only": [], "rocchio": [], "nearest": [], "logistic": []}
    for it in items:
        g = sorted(it["gold"])
        if len(g) < 4:
            continue
        perm = np.random.default_rng([SEED, it["qi"], 5]).permutation(g)
        h = len(perm) // 2
        for A, Bh in ((perm[:h], perm[h:]), (perm[h:], perm[:h])):
            sub = dict(it, ban=np.r_[it["ban"], A].astype(int), rel={ids[d]: 1 for d in Bh})
            for name, (m, hp) in {"prior only": ("cascade", hp_log), "rocchio": ("rocchio", hp_roc),
                                  "nearest": ("nearest", hp_nn), "logistic": ("logistic", hp_log)}.items():
                run = Run(m, hp, sub, X, Qe, qdoc)
                if m != "cascade":
                    for d in A:  # oracle positives, no labeled negatives
                        run.lab[int(d)] = 1
                    run.refit()
                r = run.ranking(ids)
                rows[name].append((ndcg(r, sub["rel"]), recall(r, sub["rel"], 100)))
    return {k: (float(np.mean([x[0] for x in v])), float(np.mean([x[1] for x in v])), len(v)) for k, v in rows.items()}


def grid(method, best_alpha):
    al = [None] if best_alpha is None else [None, best_alpha]
    if method == "cascade":
        return [{"alpha": a} for a in ALPHAS]
    if method == "rocchio":
        return [{"alpha": a, "beta": b, "gamma": g} for a in al for b in (0.5, 1, 2, 4) for g in (0, 0.5, 1)]
    if method == "nearest":
        return [{"alpha": a, "eta": e} for a in al for e in (0.5, 1, 2, 4)]
    if method == "logistic":
        return [{"alpha": a, "lam": l, "cu": c} for a in al for l in (0.1, 1, 10, 100) for c in (0.01, 0.1)]
    raise ValueError(method)


def main(a):
    t0 = time.time()
    ids, X, Qe, tune, ev = setup(a.rep)
    a.query_is_doc = QUERY_IS_DOC
    gpq = np.mean([len(it["gold"]) for it in tune + ev])
    print(f"{TASK} rep={a.rep} qrels={QRELS}: {len(ids)} docs, dim {X.shape[1]}, queries with gold "
          f"{len(tune) + len(ev)} ({gpq:.1f} gold/query), tune {len(tune)} / eval {len(ev)}; "
          f"verifier batches of {B}, budget up to {B * ROUNDS}; query is a document: {a.query_is_doc}\n")

    print("== Exp 0: zero labels, first stage by representation (tune split)")
    e0 = exp0(tune, ids, X, Qe, ALPHAS)
    for al, (nd, rc) in e0.items():
        print(f"   {'raw' if al is None else f'whitened, shrinkage {al}':28s} nDCG@10 {nd:.3f}  R@100 {rc:.3f}")
    best_alpha = max(ALPHAS, key=lambda al: (e0[al][0], al is None))
    e0e = exp0(ev, ids, X, Qe, [None, best_alpha])
    print(f"   chosen on tune: {best_alpha}; eval split: raw {e0e[None][0]:.3f} / {e0e[None][1]:.3f}, "
          f"chosen {e0e[best_alpha][0]:.3f} / {e0e[best_alpha][1]:.3f}\n")

    print("== Exp 2a: tune each method's hyperparameters (tune split, mean nDCG@10 at budget 100)")
    chosen, tune_res = {}, {}
    for m in ("cascade", "rocchio", "nearest", "logistic"):
        best = None
        for hp in grid(m, best_alpha):
            res = simulate(m, hp, tune, ids, X, Qe, a.query_is_doc)
            sc = mean_at(res, ROUNDS)
            print(f"   {m:9s} {json.dumps(hp):55s} nDCG@10 {sc:.3f}  (@25 {mean_at(res, 1):.3f})", flush=True)
            if best is None or sc > best[0] + 1e-12:
                best = (sc, hp, res)
        chosen[m], tune_res[m] = best[1], best[2]
    for tau in (0.3, 1.0):
        hp = dict(chosen["logistic"], tau=tau)
        res = simulate("thompson", hp, tune, ids, X, Qe, a.query_is_doc)
        sc = mean_at(res, ROUNDS)
        print(f"   thompson  {json.dumps(hp):55s} nDCG@10 {sc:.3f}", flush=True)
        if "thompson" not in chosen or sc > mean_at(tune_res["thompson"], ROUNDS) + 1e-12:
            chosen["thompson"], tune_res["thompson"] = hp, res
    print("   chosen:", json.dumps(chosen), "\n")

    print("== Exp 2b: eval split, chosen configurations, perfect verifier")
    asked = {"cascade (today: raw first stage)": {}}
    ev_res = {"cascade (today: raw first stage)": simulate("cascade", {"alpha": None}, ev, ids, X, Qe, a.query_is_doc,
                                                           log=asked["cascade (today: raw first stage)"])}
    for m in ("cascade", "rocchio", "nearest", "logistic", "thompson"):
        asked[m] = {}
        ev_res[m] = simulate(m, chosen[m], ev, ids, X, Qe, a.query_is_doc, log=asked[m])
    base = ev_res["cascade (today: raw first stage)"]
    print(f"   {'method':34s} " + "  ".join(f"nDCG@10/found @{B * r:<3d}" for r in range(1, ROUNDS + 1)) + "   R@100@100")
    for name, res in ev_res.items():
        cells = "  ".join(f"  {mean_at(res, r):.3f} / {mean_at(res, r, 2):.3f}  " for r in range(1, ROUNDS + 1))
        print(f"   {name:34s} {cells}   {mean_at(res, ROUNDS, 1):.3f}")
    print(f"\n   paired bootstrap vs today's cascade at budget {B * ROUNDS} (eval, {len(ev)} queries, 10k resamples):")
    for name, res in ev_res.items():
        if res is base:
            continue
        d, lo, hi, w, l = boot(res, base, ROUNDS)
        print(f"   {name:34s} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  better on {w}, worse on {l}")

    print("\n== Exp 2c: noisy verifier (eval split; same noise draws for every method)")
    for fn, fp in ((0.2, 0.01), (0.4, 0.03)):
        nb = simulate("cascade", {"alpha": None}, ev, ids, X, Qe, a.query_is_doc, fn, fp)
        line = f"   miss {fn:.0%}, false alarm {fp:.0%}: today's cascade {mean_at(nb, ROUNDS):.3f}"
        for m in ("rocchio", "logistic", "thompson"):
            res = simulate(m, chosen[m], ev, ids, X, Qe, a.query_is_doc, fn, fp)
            d, lo, hi, _, _ = boot(res, nb, ROUNDS)
            line += f" | {m} {mean_at(res, ROUNDS):.3f} ({d:+.3f} [{lo:+.3f}, {hi:+.3f}])"
        print(line, flush=True)

    print("\n== Exp 1: ceiling with oracle positives (half of each query's gold as positives, other half retrieved; all queries)")
    e1 = exp1(tune + ev, ids, X, Qe, a.query_is_doc, chosen["logistic"], chosen["rocchio"], chosen["nearest"])
    for k, (nd, rc, n) in e1.items():
        print(f"   {k:12s} nDCG@10 {nd:.3f}  R@100 {rc:.3f}  ({n} half-splits)")

    out = runs_dir() / f"qac_sim_{a.rep}.json"
    write_json({"chosen": chosen, "eval": ev_res, "tune": tune_res, "eval_verified": asked}, out)
    print(f"\nper-query results: {out.relative_to(ROOT)}; {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rep", default="luar", help="embeddings runs/<task>/<rep>_{doc,query}_emb.npy (embed.py)")
    main(ap.parse_args())
