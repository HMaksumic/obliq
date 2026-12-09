"""Robust Rocchio: the feedback-loop variant chosen in rocchio_lab.py (candidate B), for live runs.

Changes from the frozen loop (qac_sim.Run, method "rocchio", alpha 1.0, beta 2, gamma 1, rounds of 25 + 25),
each aimed at the live verifier's main failure, which is mistaking another author for the query's author:
  hubness    every score has CSLS's hubness term subtracted: hub_w x the doc's mean cosine to its hub_k nearest
             docs, so posts that look like everyone's stop eating judgments and attracting false "yes"es
  shrink     beta is scaled by n / (n + shrink) for n verified positives, so one or two (possibly wrong)
             yeses cannot swing the query vector
  style      Style-Embedding (centered) is appended to centered LUAR with weight style_w, so a dot product is
             (cos_LUAR + style_w * cos_Style) / (1 + style_w)
  schedule   five rounds of 10 judgments instead of two of 25
Selected on 900 synthetic tune queries under three verifier-noise models; scored once on the 100 held-out
eval queries: +0.034 to +0.046 nDCG@10 over the frozen loop, +0.036 [+0.011, +0.062] with live verdicts where
cached (results/rocchio_lab.md).

Same interface as qac_sim.Run, so qac_live.process runs it as one more arm: schedule, pick(t), observe(docs,
ys), ranking(ids), lab.
"""
import numpy as np

import qac_sim as S

CANDIDATE_B = {"alpha": 1.0, "beta": 2.0, "gamma": 1.0, "shrink": 4.0, "hub_k": 10, "hub_w": 0.5,
               "style_w": 0.05, "schedule": [10, 10, 10, 10, 10]}

# The One-shot baseline: CANDIDATE_B with the feedback switched off. Same space (LUAR + 0.05 Style-Embedding), same
# CSLS hubness term, same five verifier calls of 10 and the same final ranking rule, but the query vector never
# moves, so the 50 judged docs are the top 50 of the static hub-corrected score (shrink only scales beta, so it has
# no effect). Rocchio - One-shot is then the gain from feedback alone (run 6, results/run6_oneshot_robust_FROZEN.md).
ONESHOT_B = {**CANDIDATE_B, "beta": 0.0, "gamma": 0.0}

_SPACE = {}  # (id(X), id(Xs), alpha, style_w, hub_k) -> (refs, P, query transform, hub)


def space(X, Qe, Xs, Qs, hp):
    """Doc matrix, per-query vectors and the hubness vector for hp; computed once per corpus and setting."""
    key = (id(X), id(Xs), hp["alpha"], hp["style_w"], hp["hub_k"])
    if key not in _SPACE:
        P, Pq = S.transform(X, Qe, hp["alpha"])  # LUAR, centered and L2-normalized as in the frozen loop
        ws = hp["style_w"]
        if ws:
            mu = Xs.mean(0, dtype=np.float64) if hp["alpha"] is not None else 0.0
            Ps = (Xs - mu) / np.linalg.norm(Xs - mu, axis=1, keepdims=True)
            Pqs = (Qs - mu) / np.linalg.norm(Qs - mu, axis=1, keepdims=True)
            P = (np.hstack([P, np.sqrt(ws) * Ps]) / np.sqrt(1 + ws)).astype(np.float32)
            Pq = (np.hstack([Pq, np.sqrt(ws) * Pqs]) / np.sqrt(1 + ws)).astype(np.float32)
        hub = np.empty(len(P), np.float32)
        for i in range(0, len(P), 1000):
            Sb = P[i:i + 1000] @ P.T
            Sb[np.arange(len(Sb)), np.arange(i, i + len(Sb))] = -np.inf
            hub[i:i + 1000] = np.partition(Sb, -hp["hub_k"], axis=1)[:, -hp["hub_k"]:].mean(1)
        _SPACE[key] = ((X, Qe, Xs, Qs), P, Pq, hub)
    return _SPACE[key][1:]


class RobustRocchio:
    def __init__(self, hp, it, X, Qe, Xs, Qs):
        self.hp, self.it = hp, it
        self.schedule = list(hp["schedule"])
        self.P, Pq, hub = space(X, Qe, Xs, Qs, hp)
        self.q = Pq[it["qi"]]
        self.hub = hp["hub_w"] * hub
        self.blocked = np.zeros(len(self.P), bool)
        self.blocked[it["ban"]] = True
        self.lab = {}
        self.score = self.P @ self.q - self.hub

    def pick(self, t):
        return S.top_unseen(self.score, self.blocked, self.schedule[t])

    def observe(self, docs, ys):
        for d, y in zip(docs, ys):
            self.lab[d] = y
            self.blocked[d] = True
        pos = [d for d, y in self.lab.items() if y == 1]
        neg = [d for d, y in self.lab.items() if y == 0]
        v = self.q.astype(np.float64).copy()
        if pos:
            v += self.hp["beta"] * len(pos) / (len(pos) + self.hp["shrink"]) * self.P[pos].mean(0)
        if neg:
            v -= self.hp["gamma"] * self.P[neg].mean(0)
        self.score = self.P @ v.astype(np.float32) - self.hub

    def ranking(self, ids, k=100):
        """Verified positives, then unverified docs, then verified negatives; each group by score; banned dropped."""
        group = np.ones(len(self.score), np.int8)
        for d, y in self.lab.items():
            group[d] = 0 if y == 1 else 2
        group[self.it["ban"]] = 3
        order = np.lexsort((-self.score, group))[:k + len(self.it["ban"])]
        return [ids[i] for i in order if group[i] < 3][:k]
