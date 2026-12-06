"""Part E, distillation: label synthetic queries with a big judge, then fine-tune Qwen3-8B on its answers.

Synthetic Writing-Style only (writing_synth2). Queries: rocchio_lab.py's "extra" set, 800 queries made the way
synth_writing.py makes them from the 800 authors with no query (first post = query, banned; the other 9 = gold).
Their authors are disjoint from the eval split's, and the team already selected robust Rocchio on them. The
teacher (e.g. Sonnet 5.5 on Prime) judges LUAR's top 50 for extra queries [--start, --end) in two calls of 25,
exactly as in the cascade, with the frozen verifier prompt. Its verdicts, not the gold labels, become the training
labels. The 100 tune-split queries are left out: judge_ladder.py threshold picks the student's yes-cut on them.
Eval queries are never touched here.

    python judge_distill.py label --teacher prime:anthropic/claude-sonnet-5.5:medium --tag sonnet55 --max-usd 25
    python judge_tinker.py --task author train --train-split distill_sonnet55 --name au8b_distill_sonnet55 --lr 2e-4
    python judge_ladder.py threshold --run au8b_distill_sonnet55
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["OBLIQ_TASK"] = "writing_synth2"  # synthetic only, by construction
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import judges  # noqa: E402
import qac_live as L  # noqa: E402
import qac_sim as S  # noqa: E402
from common import ROOT, runs_dir  # noqa: E402

CACHE = runs_dir() / "judges"


def label(a):
    ids, X, Qe, tune, ev, text, qtext = L.data()
    from common import load
    corpus, queries, excluded = load()
    author = np.array([(int(d) - 1) // 10 for d in ids])  # synth_writing.py numbers each author's 10 posts in a row
    pos = {d: i for i, d in enumerate(ids)}
    qa = {int(author[pos[excluded[q["_id"]][0]]]) for q in queries}
    extra = []
    for au in sorted(set(range(author.max() + 1)) - qa):
        docs = sorted(np.flatnonzero(author == au), key=lambda i: int(ids[i]))
        extra.append({"qid": f"x{au:04d}", "row": docs[0], "ban": [docs[0]], "rel": {ids[i] for i in docs[1:]}})
    eval_authors = {int(author[i]) for it in ev for i in it["gold"]}
    assert not eval_authors & {int(x["qid"][1:]) for x in extra}, "extra authors overlap eval"
    items = extra[a.start: a.end]
    v = judges.make(a.teacher, CACHE / f"distill_{a.tag}.jsonl", a.max_usd)
    P, Pq = S.transform(X, Qe, None)
    tops = {}
    for it in items:
        it["text"] = text[ids[it["row"]]]
        s = P @ P[it["row"]]
        s[it["ban"]] = -np.inf
        tops[it["qid"]] = [ids[i] for i in np.argsort(-s, kind="stable")[:50]]

    def one(it):
        top = tops[it["qid"]]
        return [y for k in range(0, 50, 25) for y in v.judge(it["qid"], it["text"], top[k:k + 25], text)]

    with ThreadPoolExecutor(a.workers) as ex:
        ys = list(ex.map(one, items))
    rows, agree, pos, gpos = [], 0, 0, 0
    for it, y in zip(items, ys):
        for d, yy in zip(tops[it["qid"]], y):
            g = int(d in it["rel"])
            rows.append({"qid": it["qid"], "doc_id": d, "query": it["text"], "doc": text[d], "label": int(yy),
                         "gold": g})
            agree += int(yy) == g
            pos += int(yy)
            gpos += g
    out = ROOT / "judge_author" / f"pairs_distill_{a.tag}.jsonl"
    with open(out, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"== {len(items)} extra queries ({a.start}-{a.end - 1}), {len(rows)} pairs; teacher yes {pos}, gold {gpos}, "
          f"teacher agrees with gold on {agree / len(rows):.1%}; ${v.cost:.2f} total -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["label"])
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=400)
    ap.add_argument("--max-usd", type=float, default=25.0)
    ap.add_argument("--workers", type=int, default=8)
    {"label": label}[ap.parse_args().cmd](ap.parse_args())
