"""QUEST pool: the verifier-feedback loop with 50 simulated judgments per query. No API calls.

Same update rule and arms as codeclone.py (feedback.RobustRocchio, vectorized over queries), adapted: queries are
not documents (nothing banned), gold size varies per query, metrics are QUEST's (nDCG@10, R@100, MRecall@100, AP@100).

  first     zero-shot cosine, raw vectors
  cascade   judge the first stage's top 50 (2 x 25), no update; verified yes first
  loop      centered space, Rocchio beta 2 gamma 1, 2 x 25
  robust    loop + shrink 4 + CSLS hubness (k 10, w 0.5), 5 x 10
  nohub     robust without CSLS
Final ranking for every arm: verified positives, then unjudged docs, then verified negatives, each by score.

    python experiments/quest_sim.py check     # vectorized loop vs feedback.RobustRocchio on 20 queries
    python experiments/quest_sim.py run
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "src")]  # experiments/, src/
from quest_screen import OUT, load  # noqa: E402

BASE = {"alpha": 1.0, "beta": 2.0, "gamma": 1.0, "shrink": 0.0, "hub_k": 10, "hub_w": 0.0, "schedule": [25, 25]}
ARMS = {
    "cascade": dict(BASE, alpha=None, beta=0.0, gamma=0.0),
    "loop": dict(BASE),
    "robust": dict(BASE, shrink=4.0, hub_w=0.5, schedule=[10] * 5),
    "nohub": dict(BASE, shrink=4.0, hub_w=0.0, schedule=[10] * 5),
}
VERIFIERS = {"perfect": (0.0, 0.0), "writing": (0.127, 0.060), "weak": (0.25, 0.15)}  # (miss, false alarm)
SEEDS = {"perfect": (0,), "writing": (0, 1, 2), "weak": (0, 1, 2)}
NB = 10000


class Space:
    def __init__(self, E, Q):
        X, Qx = E.astype(np.float64), Q.astype(np.float64)
        mu = X.mean(0)  # qac_sim.transform with alpha 1.0 = centering; queries centered with the docs' mean
        raw, rawq = X / np.linalg.norm(X, axis=1, keepdims=True), Qx / np.linalg.norm(Qx, axis=1, keepdims=True)
        C, Cq = X - mu, Qx - mu
        C, Cq = C / np.linalg.norm(C, axis=1, keepdims=True), Cq / np.linalg.norm(Cq, axis=1, keepdims=True)
        t = lambda a: torch.tensor(a, dtype=torch.float32)
        self.P, self.Pq = {None: t(raw), 1.0: t(C)}, {None: t(rawq), 1.0: t(Cq)}
        self.N = len(E)
        self._hub = {}

    def hub(self, alpha, k):
        if (alpha, k) not in self._hub:
            P, out = self.P[alpha], []
            for i in range(0, self.N, 2000):
                S = P[i:i + 2000] @ P.T
                S[torch.arange(len(S)), torch.arange(i, i + len(S))] = -float("inf")
                out.append(S.topk(k, dim=1).values.mean(1))
            self._hub[(alpha, k)] = torch.cat(out)
        return self._hub[(alpha, k)]


def draws(seed, qs, N):
    return np.stack([np.random.default_rng([seed, int(q), 17]).random(N) for q in qs]).astype(np.float32)


def run_arm(sp, gold, rows, qids, hp, verifier, seed):
    """gold: (B, N) bool. rows: indices into the query matrix. qids: QUEST query indices, keys for the verifier
    draws. Returns final scores and judged gold."""
    P, B = sp.P[hp["alpha"]], len(qids)
    hubv = hp["hub_w"] * sp.hub(hp["alpha"], hp["hub_k"]) if hp["hub_w"] else 0.0
    q = sp.Pq[hp["alpha"]][torch.tensor(rows)]
    miss, fa = VERIFIERS[verifier]
    u = torch.tensor(draws(seed, qids, sp.N)) if verifier != "perfect" else None
    blocked = torch.zeros((B, sp.N), dtype=torch.bool)
    group = torch.ones((B, sp.N), dtype=torch.int8)
    pos_s, neg_s = torch.zeros_like(q), torch.zeros_like(q)
    npos, nneg, found = torch.zeros(B), torch.zeros(B), torch.zeros(B)
    score = q @ P.T - hubv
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
        w = torch.where(npos > 0, hp["beta"] * npos / (npos + hp["shrink"]).clamp(min=1e-9), 0.0)
        v += w[:, None] * pos_s / npos.clamp(min=1)[:, None]
        v -= torch.where(nneg > 0, hp["gamma"], 0.0)[:, None] * neg_s / nneg.clamp(min=1)[:, None]
        score = v @ P.T - hubv
    return score.double() - 1e3 * group.double(), found


def metrics(final, gold, k=100):
    ng = gold.sum(1).float()
    top = final.topk(k, dim=1).indices
    rel = gold.gather(1, top).float()
    ranks = torch.arange(1, k + 1, dtype=torch.float32)
    disc = 1 / torch.log2(ranks[:10] + 1)
    ideal = torch.stack([disc[:int(min(10, n))].sum() for n in ng])
    return {"ndcg10": ((rel[:, :10] * disc).sum(1) / ideal).numpy(),
            "r100": (rel.sum(1) / ng).numpy(),
            "mrecall100": (rel.sum(1) >= torch.clamp(ng, max=k)).float().numpy(),
            "ap100": ((rel * rel.cumsum(1) / ranks).sum(1) / torch.clamp(ng, max=k)).numpy()}


def setup():
    _, qs, gold_ids = load()
    pool, sq = np.load(OUT / "pool.npy"), np.load(OUT / "queries.npy")
    E, Q = np.load(OUT / "doc_emb.npy"), np.load(OUT / "q_emb.npy")
    pos = {d: j for j, d in enumerate(pool)}
    gold = torch.zeros((len(sq), len(pool)), dtype=torch.bool)
    for b, i in enumerate(sq):
        gold[b, [pos[d] for d in gold_ids[i]]] = True
    return qs, sq, E, Q, gold


def check(nq=20):
    import feedback as F
    qs, sq, E, Q, gold = setup()
    sp = Space(E, Q)
    sel = np.arange(nq)
    bad = 0
    for arm, hp in ARMS.items():
        for ver in ("perfect", "writing"):
            final, _ = run_arm(sp, gold[sel], sel, sq[sel], hp, ver, 0)
            for b in sel:
                g = set(torch.nonzero(gold[b]).flatten().tolist())
                run = F.RobustRocchio(dict(hp, style_w=0.0), {"qi": int(b), "ban": np.array([], int)}, E, Q, None, None)
                u = draws(0, [sq[b]], sp.N)[0]
                miss, fa = VERIFIERS[ver]
                for t in range(len(run.schedule)):
                    docs = run.pick(t)
                    gg = np.isin(docs, list(g))
                    ys = gg if ver == "perfect" else np.where(gg, u[docs] >= miss, u[docs] < fa)
                    run.observe(docs, ys.astype(int).tolist())
                ref = np.array(run.ranking(list(range(sp.N)), k=100))
                ours = final[b].topk(100).indices.numpy()
                grp = {d: 0 if v == 1 else 2 for d, v in run.lab.items()}
                same = np.array([grp.get(a, 1) == grp.get(c, 1) for a, c in zip(ref, ours)])
                agree = np.mean((ref == ours) | (same & (np.abs(run.score[ref] - run.score[ours]) < 1e-5)))
                if agree < 0.99:
                    bad += 1
                    print(f"   mismatch {arm} {ver} query {b}: {agree:.3f} of top 100 positions agree", flush=True)
    print(f"check: {bad} of {len(ARMS) * 2 * nq} (arm, verifier, query) runs disagree with feedback.RobustRocchio")
    return bad == 0


def ci(v, rng):
    b = rng.integers(0, len(v), (NB, len(v)))
    m = v[b].mean(1)
    return f"{v.mean():+.3f} [{np.percentile(m, 2.5):+.3f}, {np.percentile(m, 97.5):+.3f}]"


def run():
    qs, sq, E, Q, gold = setup()
    sp = Space(E, Q)
    tmpl = np.array([qs[i]["metadata"]["template"] for i in sq])
    first = metrics(sp.Pq[None] @ sp.P[None].T, gold)
    res = {}
    for ver, seeds in SEEDS.items():
        for arm, hp in ARMS.items():
            acc = []
            for seed in seeds:
                final, found = run_arm(sp, gold, np.arange(len(sq)), sq, hp, ver, seed)
                m = metrics(final, gold)
                m["found"] = (found / gold.sum(1)).numpy()
                acc.append(m)
            res[(ver, arm)] = {k: np.mean([a[k] for a in acc], 0) for k in acc[0]}
    rng = np.random.default_rng(0)
    names = [("ndcg10", "nDCG@10"), ("r100", "R@100"), ("mrecall100", "MRecall@100"), ("ap100", "AP@100")]
    out = [f"== QUEST pool simulation: {len(sq)} test queries, {sp.N} docs (gold + BM25 top 100 over the full corpus "
           f"+ 5,000 random), Qwen3-Embedding-0.6B; 50 judgments per query; 95% CIs resample queries",
           f"   verifiers (miss, false alarm): " + ", ".join(f"{k} {v}" for k, v in VERIFIERS.items()), "",
           "   first stage (zero-shot): " + "  ".join(f"{n} {first[k].mean():.3f}" for k, n in names)]
    for ver in SEEDS:
        out += ["", f"== verifier {ver}"]
        out.append(f"   {'arm':<8} " + " ".join(f"{n:>11}" for _, n in names) + "   found   R@100 gain over cascade")
        for arm in ARMS:
            m = res[(ver, arm)]
            gain = "" if arm == "cascade" else ci(m["r100"] - res[(ver, "cascade")]["r100"], rng)
            out.append(f"   {arm:<8} " + " ".join(f"{m[k].mean():>11.3f}" for k, _ in names)
                       + f"   {m['found'].mean():.3f}   {gain}")
    out += ["", "== R@100 per template, writing verifier: first stage | cascade | loop | robust"]
    for t in sorted(set(tmpl)):
        s = tmpl == t
        out.append(f"   {t:<30} n={s.sum():<3} " + " | ".join(
            f"{v:.3f}" for v in [first['r100'][s].mean()] + [res[('writing', a)]['r100'][s].mean()
                                                              for a in ("cascade", "loop", "robust")]))
    txt = "\n".join(out)
    print(txt)
    (OUT.parents[1] / "results" / "quest_sim.txt").write_text(txt + "\n")


if __name__ == "__main__":
    ok = check() if sys.argv[1] == "check" else run()
