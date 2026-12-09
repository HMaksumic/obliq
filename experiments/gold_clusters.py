"""How tightly does each task's gold cluster in the space Rocchio runs in? PCA and t-SNE pictures plus full-space
numbers, for Math (OBLIQ-IR-3B on problem + sketch, the best Math space) and real Writing (LUAR-MUD).

Points are every non-filler doc (gold and the queries' own docs), coloured by gold group (the 10 largest groups
in colour, the rest mid-grey), drawn over filler in light grey (all 3,320 for Math, a 2,000-doc sample for
Writing). Queries are not marked: 512 of Writing's 513 gold docs are also some query's own doc. Both views use the space after qac_sim.transform (centered, L2-normalized), which is what the
feedback loop and the cohesion measure use. t-SNE: cosine, on the top 50 PCA components, perplexity 30, seed 0.

Full-space numbers (computed in the original dimension, not the 2-D picture), per non-filler doc whose group
has >= 2 docs:
  R-precision      of its s-1 nearest docs in the whole corpus (s = group size), the share from its own group
  mate percentile  a typical group-mate is closer to it than this share of the corpus
  within / random  mean cosine to group-mates vs to random corpus docs

    .venv-qac/bin/python experiments/gold_clusters.py                  # the two defaults
    .venv-qac/bin/python experiments/gold_clusters.py writing:qwen3    # another embedding, same layout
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
import attribute_encoding as A
import qac_sim as S
from common import ROOT

SPACES = {"math": ("obliq-sketch", "OBLIQ-IR-3B, problem + sketch"), "writing": ("luar", "LUAR-MUD")}
LABELS = {"qwen3": "Qwen3-Embedding-0.6B (semantic)", "luar_crud": "LUAR-CRUD", "style": "Style-Embedding",
          "styledistance": "StyleDistance"}
N_FILLER, TOP, SEED = {"math": None, "writing": 2000}, 10, 0
OUT = ROOT / "results"


def stats(P, group):
    nf = np.flatnonzero(group >= 0)
    sizes = np.bincount(group[nf])
    rprec, pct, within = [], [], []
    for d in nf:
        mates = nf[(group[nf] == group[d]) & (nf != d)]
        if len(mates) == 0:
            continue
        s = P @ P[d]
        s[d] = -np.inf
        order = np.argsort(-s)
        rank = np.empty(len(s), int)
        rank[order] = np.arange(len(s))
        rprec.append(np.isin(order[:len(mates)], mates).mean())
        pct.append(np.median(1 - rank[mates] / (len(s) - 1)))
        within.append(s[mates].mean())
    r = np.random.default_rng(SEED)
    i, j = r.integers(0, len(P), (2, 200_000))
    keep = i != j
    rand = np.einsum("ij,ij->i", P[i[keep]], P[j[keep]]).mean()
    return dict(n_gold=len(nf), n_groups=int((sizes > 0).sum()), rprec=np.mean(rprec), pct=np.median(pct),
                within=np.mean(within), rand=rand, n_docs=len(P))


def plot(task, space=None):
    """space: another embedding of the task (e.g. qwen3); same filler sample, groups and colours as the default."""
    D = A.task_data(task)
    name, label = (space, LABELS.get(space, space)) if space else SPACES[task]
    X, Qe = D["spaces"][name]
    P, _ = S.transform(X, Qe, 1.0)
    P = np.asarray(P, np.float64)
    group = D["docgroup"]
    st = stats(P, group)

    gold = np.flatnonzero(group >= 0)
    filler = np.flatnonzero(group < 0)
    r = np.random.default_rng(SEED)
    if N_FILLER[task] and len(filler) > N_FILLER[task]:
        filler = np.sort(r.choice(filler, N_FILLER[task], replace=False))
    rows = np.concatenate([filler, gold])
    Z = P[rows]
    pca = PCA(n_components=50, random_state=SEED).fit(Z)
    Zp = pca.transform(Z)
    Zt = TSNE(n_components=2, metric="cosine", perplexity=30, init="pca", random_state=SEED).fit_transform(Zp)

    sizes = np.bincount(group[gold])
    top = list(np.argsort(-sizes)[:TOP])
    colours = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.2))
    for ax, E, title in ((axes[0], Zp[:, :2], f"PCA (PC1 + PC2 explain {pca.explained_variance_ratio_[:2].sum():.1%})"),
                         (axes[1], Zt, "t-SNE (cosine, perplexity 30)")):
        nfil = len(filler)
        ax.scatter(E[:nfil, 0], E[:nfil, 1], s=4, c="#d9d9d9", lw=0, label="filler", rasterized=True)
        g = group[gold]
        Eg = E[nfil:]
        other = ~np.isin(g, top)
        ax.scatter(Eg[other, 0], Eg[other, 1], s=14, c="#8c8c8c", lw=0, label=f"other {st['n_groups'] - TOP} gold groups")
        for k, grp in enumerate(top):
            m = g == grp
            ax.scatter(Eg[m, 0], Eg[m, 1], s=26, color=colours[k], lw=0, label=f"group {k + 1} ({sizes[grp]} docs)")
        ax.set_title(title)
        ax.set_xticks([]), ax.set_yticks([])
    axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, frameon=False, markerscale=1.2)
    fig.suptitle(
        f"{task.capitalize()}: {label}. {st['n_gold']} gold docs in {st['n_groups']} groups, "
        f"{st['n_docs'] - st['n_gold']} filler ({len(filler)} drawn)\n"
        f"full space: R-precision {st['rprec']:.2f} | typical group-mate closer than {st['pct']:.1%} of the corpus | "
        f"cosine within group {st['within']:.3f} vs random pair {st['rand']:.3f}", fontsize=11)
    fig.tight_layout()
    path = OUT / (f"gold_clusters_{task}_{space}.png" if space else f"gold_clusters_{task}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(task, path, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in st.items()}, flush=True)


if __name__ == "__main__":
    import sys
    # args like "writing:qwen3" pick another embedding; no args redraws the two defaults
    for arg in sys.argv[1:] or ["math", "writing"]:
        t, _, sp = arg.partition(":")
        plot(t, sp or None)
