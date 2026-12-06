"""CrossNews as a Writing-Style-shaped authorship benchmark: 500 journalists x 10 articles (1 query + 9 gold each).
Screens the three conditions with simulated verdicts (no API calls), reusing codeclone.py's loop.

    python -I screen.py build          # sample 10 articles per author -> out/corpus.json, out/labels.npy
    python -I screen.py embed luar qwen3
    python -I screen.py sim
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
REPO_SRC = Path("/Users/hm/Documents/git/obliq-retrieval/src")
PER, SEED, MIN_WORDS = 10, 0, 60
DATELINE = re.compile(r"^\s*[A-Z][A-Z .,'/&-]{1,40}(\([^)]{0,30}\))?\s*[-–—:]+\s*")


def build():
    d = json.load(open(HERE / "data" / "raw_data" / "crossnews_gold.json"))
    by = {}
    for x in d:
        if x["genre"] != "Article" or "By " in x["text"][:60]:
            continue
        t = DATELINE.sub("", x["text"]).strip()
        if len(t.split()) >= MIN_WORDS:
            by.setdefault(x["author"], []).append((x["id"], t, x["source"]))
    rng = np.random.default_rng(SEED)
    docs, labels, authors = [], [], sorted(a for a, v in by.items() if len(v) >= PER)
    for k, a in enumerate(authors):
        for j in rng.choice(len(by[a]), PER, replace=False):
            i, t, s = by[a][j]
            docs.append({"id": i, "author": a, "source": s, "text": t})
            labels.append(k)
    json.dump({"code": [x["text"] for x in docs], "meta": docs}, open(OUT / "corpus.json", "w"))
    np.save(OUT / "labels.npy", np.array(labels))
    w = np.array([len(x["text"].split()) for x in docs])
    print(f"build: {len(authors)} authors x {PER} = {len(docs)} articles; words median {int(np.median(w))}; "
          f"datelines stripped; bylined articles dropped")


def embed(names):
    sys.path.insert(0, str(REPO_SRC))
    import embed as E
    texts = json.load(open(OUT / "corpus.json"))["code"]
    for n in names:
        t0 = time.time()
        X = getattr(E, n)(texts).astype(np.float32)
        np.save(OUT / f"{n}_emb.npy", X)
        print(f"embed {n}: {X.shape}, {time.time() - t0:.0f}s on {E.DEV}", flush=True)


def sim():
    import os
    os.environ["CODECLONE_RUNS"] = str(OUT)
    sys.path.insert(0, str(REPO_SRC))
    import torch
    import codeclone as C
    y = np.load(OUT / "labels.npy")
    meta = json.load(open(OUT / "corpus.json"))["meta"]
    src = np.array([m["source"] for m in meta])
    qs = np.array([np.flatnonzero(y == a)[0] for a in range(y.max() + 1)])  # first sampled article = query
    lines = [f"== CrossNews articles: {len(qs)} queries (one per author), {len(y)} docs, 9 gold each; 50 judgments; "
             f"verifiers (miss, false alarm): " + ", ".join(f"{k} {v}" for k, v in C.VERIFIERS.items())]

    def ndcg10(final, gold):
        top = final.topk(10, dim=1).indices
        rel = gold.gather(1, top).float()
        disc = 1 / torch.log2(torch.arange(2, 12).float())
        return ((rel * disc).sum(1) / disc[:9].sum()).numpy()  # 9 gold: ideal = 9 hits in the top 10

    for n in ("luar", "qwen3"):
        if not (OUT / f"{n}_emb.npy").exists():
            continue
        sp = C.Space(np.load(OUT / f"{n}_emb.npy"), y, "cpu")
        s, gold = C.first_stage(sp, qs)
        gold[torch.arange(len(qs)), torch.tensor(qs)] = False
        top50 = gold.gather(1, s.topk(50, dim=1).indices).sum(1).float().numpy()
        same_src = np.mean([np.mean(src[s[b].topk(10).indices.numpy()] == src[q]) for b, q in enumerate(qs)])
        reach = C.reach(sp, qs)
        lines += ["", f"== {n}: first stage nDCG@10 {ndcg10(s, gold).mean():.3f}  MAP@R {C.metrics(s, gold | (torch.arange(len(y))[None] == torch.tensor(qs)[:, None]))['map_r'].mean():.3f}"
                  f"  gold in top 50 {top50.mean():.2f}  reach (centroid of 3, MAP of the other 6) {reach.mean():.3f}"
                  f"  top-10 same outlet as query {same_src:.2f}"]
        for ver, seeds in C.SEEDS.items():
            row = []
            for arm, hp in C.ARMS.items():
                nd, fd = [], []
                for seed in seeds:
                    final, g, found = C.run_arm(sp, qs, hp, ver, seed)
                    g = g.clone()
                    g[torch.arange(len(qs)), torch.tensor(qs)] = False
                    nd.append(ndcg10(final, g))
                    fd.append((found / 9).numpy())
                row.append((arm, np.mean(nd, 0), np.mean(fd, 0)))
            cas = row[0][1]
            lines.append(f"   {ver:<8} " + "  ".join(
                f"{a} {v.mean():.3f}" + ("" if a == "cascade" else f" ({v.mean() - cas.mean():+.3f})")
                for a, v, _ in row) + "  | gold found " + " / ".join(f"{a} {f.mean():.2f}" for a, _, f in row))
    txt = "\n".join(lines)
    print(txt)
    (OUT / "sim.txt").write_text(txt + "\n")


if __name__ == "__main__":
    cmd = sys.argv[1]
    build() if cmd == "build" else embed(sys.argv[2:]) if cmd == "embed" else sim()
