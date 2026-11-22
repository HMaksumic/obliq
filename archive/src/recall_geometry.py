"""Where do first-stage misses sit? A diagnostic for choosing a recall architecture (synthetic sets only).

For each first stage, seeds = its top 100. Expanding the seeds through a document neighbour graph
(kNN in an embedding view, or the hearing structure on Congress) gives a candidate set E_h after h hops.
Graph search only pays if E_h holds more gold than going equally deep in the first-stage ranking
(top-|E_h|), so every expansion row is printed next to that size-matched control.

    CUDA_VISIBLE_DEVICES=1 python recall_geometry.py congress_synth2 twitter_synth2
"""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
K_NN, SEEDS = 10, 100


def knn(emb_path, k=K_NN):
    """Top-k cosine neighbours (self excluded), cached next to the embeddings."""
    cache = Path(str(emb_path).replace(".npy", f"_knn{k}.npy"))
    if cache.exists():
        return np.load(cache)
    import torch
    D = torch.from_numpy(np.load(emb_path).astype(np.float16)).cuda()
    D = torch.nn.functional.normalize(D.float(), dim=1).half()
    out = np.zeros((len(D), k), np.int32)
    for i in range(0, len(D), 2048):
        s = D[i: i + 2048] @ D.T
        s[torch.arange(len(s)), torch.arange(i, i + len(s))] = -1e4
        out[i: i + 2048] = s.topk(k, dim=1).indices.cpu().numpy()
    np.save(cache, out)
    return out


def ranks_of_gold(S, gold_idx):
    """1-based rank of each gold doc under the score row S."""
    order = np.argsort(-S)
    pos = np.empty(len(S), np.int64)
    pos[order] = np.arange(1, len(S) + 1)
    return order, [int(pos[g]) for g in gold_idx]


def expand(seeds, nbrs, hops):
    """seeds: set of doc indices; nbrs: callable idx -> iterable of neighbour indices."""
    seen, frontier, sizes = set(seeds), set(seeds), []
    for _ in range(hops):
        nxt = set()
        for d in frontier:
            nxt.update(nbrs(d))
        frontier = nxt - seen
        seen |= frontier
        sizes.append(set(seen))
    return sizes


def analyse(task, firsts, views):
    os.environ["OBLIQ_TASK"] = task
    data = ROOT / "data" / task
    corpus = [json.loads(l)["_id"] for l in open(data / "corpus.jsonl")]
    queries = [json.loads(l)["_id"] for l in open(data / "queries.jsonl")]
    idx = {d: i for i, d in enumerate(corpus)}
    qrels_file = "qrels_impl.tsv" if (data / "qrels_impl.tsv").exists() else "qrels.tsv"
    gold = defaultdict(list)
    for line in list(open(data / qrels_file))[1:]:
        q, d, s = line.rstrip("\n").split("\t")
        if int(s) > 0 and d in idx:
            gold[q].append(idx[d])
    qs = [(i, q) for i, q in enumerate(queries) if gold[q]]
    N = len(corpus)
    print(f"\n=== {task}: {len(qs)} queries with gold ({qrels_file}), {N} docs, "
          f"{np.mean([len(gold[q]) for _, q in qs]):.1f} gold/query; seeds = top {SEEDS}, kNN k={K_NN}")
    for fname, S in firsts.items():
        print(f"\n-- first stage: {fname}")
        orders, golds = {}, {}
        for i, q in qs:
            orders[q], _ = ranks_of_gold(S[i], gold[q])
            golds[q] = set(gold[q])

        def rec(sets):  # mean per-query gold recall of a candidate set per query
            return np.mean([len(golds[q] & sets[q]) / len(golds[q]) for _, q in qs])

        def ranked(n):
            return {q: set(orders[q][:n].tolist()) for _, q in qs}

        for n in (10, 100, 1000, 10000):
            print(f"   ranking top {n:>6}: recall {rec(ranked(n)):.3f}")
        for vname, nb in views.items():
            per_hop = defaultdict(dict)
            for _, q in qs:
                for h, s in enumerate(expand(set(orders[q][:SEEDS].tolist()), nb, 2), 1):
                    per_hop[h][q] = s
            for h in (1, 2):
                size = int(np.mean([len(s) for s in per_hop[h].values()]))
                print(f"   {vname:>14} {h} hop: |E| {size:>6}  recall {rec(per_hop[h]):.3f}"
                      f"   | ranking top {size:>6}: {rec(ranked(size)):.3f}")
        # Where do the misses sit? Gold outside the top 1000: rank and distance to the seeds.
        miss = [(q, g) for _, q in qs for g in golds[q] if g not in set(orders[q][:1000].tolist())]
        if miss:
            r = []
            for q, g in miss:
                r.append(int(np.where(orders[q] == g)[0][0]) + 1)
            print(f"   gold missing from top 1000: {len(miss)} ({len(miss) / sum(len(golds[q]) for _, q in qs):.0%}); "
                  f"their rank: median {int(np.median(r))}, p25 {int(np.percentile(r, 25))}, p75 {int(np.percentile(r, 75))}")
    return qs, gold, idx


def gold_clustering(task, gold, qs, emb_views):
    """Multi-gold tasks: are a query's gold docs each other's neighbours? (vs the chance rate)"""
    for vname, path in emb_views.items():
        import torch
        D = torch.nn.functional.normalize(torch.from_numpy(np.load(path).astype(np.float32)).cuda(), dim=1)
        within100, chance, sims, rnd = [], [], [], []
        rng = np.random.default_rng(0)
        for _, q in qs:
            g = gold[q]
            if len(g) < 2:
                continue
            G = D[g]
            s = G @ D.T  # gold vs all
            top = s.topk(101, dim=1).indices.cpu().numpy()
            gs = set(g)
            within100.append(np.mean([len((set(t) - {gi}) & gs) / (len(g) - 1) for gi, t in zip(g, top)]))
            chance.append(100 / len(D))
            gg = (G @ G.T).cpu().numpy()
            sims.append(gg[np.triu_indices(len(g), 1)].mean())
            rnd.append((G @ D[rng.integers(0, len(D), 200)].T).mean().item())
        print(f"   gold clustering, {vname}: other gold in a gold doc's 100-NN {np.mean(within100):.3f} "
              f"(chance {np.mean(chance):.4f}); gold-gold cos {np.mean(sims):.3f} vs gold-random {np.mean(rnd):.3f}")


def main():
    sys.path.insert(0, str(ROOT / "src"))
    from score import rrf
    for task in sys.argv[1:]:
        runs = ROOT / "runs" / task
        L = lambda n: np.load(runs / f"{n}_scores.npy")
        if task.startswith("congress"):
            text_emb, desc_emb = ROOT / "runs/congress/qwen3_doc_emb.npy", ROOT / "congress_big/desc/emb.npy"
            firsts = {"base (post: dense+BM25)": rrf(L("qwen3-0.6b"), L("bm25"))}
            firsts["Qwen rewrite (honest)"] = rrf(L("qwen3-0.6b"), L("bm25"), L("hyde_qwen_dense"), L("hyde_qwen_bm25"))
            firsts["Sonnet rewrite (self-inverted)"] = rrf(L("qwen3-0.6b"), L("bm25"), L("hyde_dense"), L("hyde_bm25"))
            corpus = [json.loads(l)["_id"] for l in open(ROOT / "data" / task / "corpus.jsonl")]
            hearing = defaultdict(list)
            for i, d in enumerate(corpus):
                hearing[d.split("_p")[0]].append(i)
            hear_of = [hearing[d.split("_p")[0]] for d in corpus]
            pos = {}
            for h, members in hearing.items():
                for j, i in enumerate(sorted(members, key=lambda i: corpus[i])):
                    pos[i] = (h, j)
            order_in = {h: sorted(m, key=lambda i: corpus[i]) for h, m in hearing.items()}
            sizes = [len(m) for m in hearing.values()]
            print(f"\n{task}: {len(hearing)} hearings, passages per hearing median {int(np.median(sizes))}, "
                  f"p90 {int(np.percentile(sizes, 90))}")

            def adjacent(i, w=3):
                h, j = pos[i]
                m = order_in[h]
                return m[max(0, j - w): j + w + 1]
            Kt, Kd = knn(text_emb), knn(desc_emb)
            views = {"kNN text": lambda i: Kt[i], "kNN desc": lambda i: Kd[i],
                     "adjacent ±3": adjacent}
            qs, gold, idx = analyse(task, firsts, views)
            # Is the right hearing found even when the passage is not?
            for fname, S in firsts.items():
                hit_h, miss_p = 0, 0
                for i, q in qs:
                    top = np.argsort(-S[i])[:100]
                    g = gold[q][0]
                    if g in set(top.tolist()):
                        continue
                    miss_p += 1
                    hit_h += any(corpus[t].split("_p")[0] == corpus[g].split("_p")[0] for t in top)
                print(f"   {fname}: gold passage missing from top 100 in {miss_p} queries; "
                      f"its hearing IS in the top 100 for {hit_h} ({hit_h / max(miss_p, 1):.0%})")
        else:  # twitter
            text_emb, gloss_emb = ROOT / "runs/twitter/qwen3_doc_emb.npy", ROOT / "runs/twitter/gloss_doc_emb.npy"
            firsts = {"dense+gloss": rrf(L("gloss"), L("qwen3-0.6b")),
                      "dense+gloss+Sonnet example tweets": rrf(L("gloss"), L("qwen3-0.6b"), L("hyde_sonnet"))}
            Kt, Kg = knn(text_emb), knn(gloss_emb)
            qs, gold, idx = analyse(task, firsts, {"kNN text": lambda i: Kt[i], "kNN gloss": lambda i: Kg[i]})
            gold_clustering(task, gold, qs, {"text": text_emb, "gloss": gloss_emb})


if __name__ == "__main__":
    main()
