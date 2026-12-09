"""How close is each AuthBench query to its one positive, in a style space (LUAR-MUD) and a semantic space
(multilingual-e5-large)? A 2 x 2 figure (rows: the two embeddings, columns: PCA and t-SNE), as gold_clusters.py
for Writing-Style.

Data: our 200 English AuthBench test queries (results/authbench.md), each with exactly one positive in the
21,808-candidate pool (every language). Points: the 200 queries (hollow circles) and their 200 positives (filled),
over a 2,000-candidate random sample of the rest of the pool (light grey). Ten random pairs are coloured and joined
by a line; the other 190 pairs are mid-grey. The filler sample and the coloured pairs are the same in both rows.
Both spaces are centered on the pool and L2-normalized (qac_sim.transform, alpha 1.0). t-SNE: cosine, on the top
50 PCA components, perplexity 30, seed 0.

Full-space numbers per space (whole pool, not the picture):
  P@1               share of queries whose nearest candidate is the positive
  positive percentile  the positive is closer to its query than this share of the pool (median over queries)
  cos query-positive vs query-random

    OBLIQ_TASK=authbench_en .venv-qac/bin/python experiments/authbench_clusters.py
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "src")]  # experiments/, src/
import qac_sim as S
from authbench import english_queries, setup
from common import ROOT, runs_dir

N_FILLER, N_COL, SEED = 2000, 10, 0


def spaces(ids, items):
    corpus, queries, ids_, items_, X, Qe, *_ = setup()
    qs, *_ , C = english_queries()
    row = {q["query_id"]: i for i, q in enumerate(qs)}
    assert [c["candidate_id"] for c in C] == ids
    D5, Q5all = np.load(runs_dir() / "e5_doc_emb.npy"), np.load(runs_dir() / "e5_allen_query_emb.npy")
    Q5 = Q5all[[row[it["qid"]] for it in items]]
    Ql = Qe[[it["qi"] for it in items]]
    return {"LUAR-MUD (style / authorship)": (X, Ql), "multilingual-e5-large (semantic)": (D5, Q5)}


def stats(P, Pq, pos):
    s = Pq @ P.T  # (200, pool)
    sp = s[np.arange(len(pos)), pos]
    p1 = (s.argmax(1) == pos).mean()
    pct = np.median((s < sp[:, None]).sum(1) / (s.shape[1] - 1))
    rnd = np.random.default_rng(SEED).integers(0, P.shape[0], (len(pos), 200))
    return dict(p1=p1, pct=pct, cos_pos=sp.mean(), cos_rand=np.take_along_axis(s, rnd, 1).mean())


def main():
    corpus, queries, ids, items, *_ = setup()
    pos = np.array([next(iter(it["gold"])) for it in items])
    assert all(len(it["gold"]) == 1 for it in items)
    r = np.random.default_rng(SEED)
    rest = np.setdiff1d(np.arange(len(ids)), pos)
    filler = np.sort(r.choice(rest, N_FILLER, replace=False))
    col = r.choice(len(items), N_COL, replace=False)
    colours = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(2, 2, figsize=(15, 14))
    for row_ax, (label, (X, Qv)) in zip(axes, spaces(ids, items).items()):
        P, Pq = S.transform(X.astype(np.float32), Qv.astype(np.float32), 1.0)
        P, Pq = np.asarray(P, np.float64), np.asarray(Pq, np.float64)
        st = stats(P, Pq, pos)
        Z = np.vstack([P[filler], P[pos], Pq])
        nf, n = len(filler), len(pos)
        pca = PCA(n_components=50, random_state=SEED).fit(Z)
        Zp = pca.transform(Z)
        Zt = TSNE(n_components=2, metric="cosine", perplexity=30, init="pca", random_state=SEED).fit_transform(Zp)
        for ax, E, title in ((row_ax[0], Zp[:, :2], f"PCA (PC1 + PC2 explain {pca.explained_variance_ratio_[:2].sum():.1%})"),
                             (row_ax[1], Zt, "t-SNE (cosine, perplexity 30)")):
            Ef, Ep, Eq = E[:nf], E[nf:nf + n], E[nf + n:]
            ax.scatter(Ef[:, 0], Ef[:, 1], s=4, c="#d9d9d9", lw=0, label="other candidates (2,000 drawn)", rasterized=True)
            grey = np.setdiff1d(np.arange(n), col)
            ax.scatter(Ep[grey, 0], Ep[grey, 1], s=12, c="#8c8c8c", lw=0, label="positive, other 190 pairs")
            ax.scatter(Eq[grey, 0], Eq[grey, 1], s=14, facecolors="none", edgecolors="#8c8c8c", lw=0.7,
                       label="query, other 190 pairs")
            for k, i in enumerate(col):
                ax.plot([Eq[i, 0], Ep[i, 0]], [Eq[i, 1], Ep[i, 1]], color=colours[k], lw=1.2, alpha=0.8)
                ax.scatter(Ep[i, 0], Ep[i, 1], s=40, color=colours[k], lw=0, zorder=3)
                ax.scatter(Eq[i, 0], Eq[i, 1], s=55, facecolors="none", edgecolors=colours[k], lw=1.6, zorder=3)
            ax.set_title(f"{label}: {title}", fontsize=11)
            ax.set_xticks([]), ax.set_yticks([])
        row_ax[1].text(1.02, 0.5,
                       f"full pool ({len(ids):,}):\nP@1 {st['p1']:.3f}\npositive closer than\n{st['pct']:.1%} of the pool\n"
                       f"(median query)\ncos query-positive {st['cos_pos']:.3f}\nvs random {st['cos_rand']:.3f}",
                       transform=row_ax[1].transAxes, fontsize=9, va="center")
        print(label, {k: round(float(v), 4) for k, v in st.items()}, flush=True)
    h = [plt.Line2D([], [], ls="", marker="o", ms=3, color="#d9d9d9"),
         plt.Line2D([], [], ls="", marker="o", ms=5, color="#8c8c8c"),
         plt.Line2D([], [], ls="", marker="o", ms=6, mfc="none", mec="#8c8c8c"),
         plt.Line2D([], [], color=colours[0], marker="o", ms=6, mfc="none", mec=colours[0])]
    fig.legend(h, ["other candidates (2,000 of 21,608 drawn)", "positive (190 pairs)", "query (190 pairs)",
                   "10 coloured pairs: query (hollow) - positive (filled)"], loc="lower center", ncol=4, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("AuthBench, 200 English test queries: each query and its one positive, style vs semantic space",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0.02, 1, 0.98))
    out = ROOT / "results" / "authbench_clusters.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
