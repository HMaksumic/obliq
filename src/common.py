"""Shared paths, data loading and evaluation for Writing-Style.

A task is a folder data/<task>/ holding corpus.jsonl, queries.jsonl, qrels.tsv and (optionally)
per_query_excluded_ids.json. OBLIQ_TASK picks the default task for every script:
  writing         the real OBLIQ-Bench queries (test-only: scored only by frozen configurations)
  writing_synth2  the synthetic tuning set (synth_writing.py --v2)
Every loader also takes an explicit task, so one process can read both.
"""
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TASK = os.environ.get("OBLIQ_TASK", "writing")
DATA = ROOT / "data" / TASK
REAL, SYNTH = "writing", "writing_synth2"


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f)


def data_dir(task=None):
    return ROOT / "data" / (task or TASK)


def runs_dir(task=None):
    """Where embeddings, score matrices, verdict caches and per-query results go (gitignored)."""
    return ROOT / "runs" / (task or TASK)


def is_synthetic(task=None):
    return "_synth" in (task or TASK)


def load(task=None):
    d = data_dir(task)
    corpus, queries = read_jsonl(d / "corpus.jsonl"), read_jsonl(d / "queries.jsonl")
    ex = d / "per_query_excluded_ids.json"
    excluded = read_json(ex) if ex.exists() else {}
    return corpus, queries, excluded


def load_qrels(name="qrels.tsv", task=None):
    qrels = defaultdict(dict)
    with open(data_dir(task) / name) as f:
        next(f)
        for line in f:
            q, d, s = line.rstrip("\n").split("\t")
            qrels[q][d] = int(s)
    return qrels


def load_embeddings(rep="luar", task=None):
    """(doc embeddings, query embeddings) as float32, rows aligned with corpus.jsonl / queries.jsonl."""
    r = runs_dir(task)
    return (np.load(r / f"{rep}_doc_emb.npy").astype(np.float32),
            np.load(r / f"{rep}_query_emb.npy").astype(np.float32))


def gold_items(corpus, queries, excluded, qrels):
    """Per-query records for every query with at least one positive, sorted by query id.

    qid, qi (row in queries.jsonl), rel ({doc id: grade}), gold (corpus row indices) and ban (corpus row
    indices excluded from this query's results, e.g. the query snippet itself)."""
    ids = [d["_id"] for d in corpus]
    pos = {d: i for i, d in enumerate(ids)}
    items = []
    for qi, q in enumerate(queries):
        rel = {d: s for d, s in qrels.get(q["_id"], {}).items() if s > 0}
        if not rel:
            continue
        ban = sorted(pos[d] for d in excluded.get(q["_id"], []) if d in pos)
        gold = {pos[d] for d in rel}
        assert not gold & set(ban), q["_id"]
        items.append({"qid": q["_id"], "qi": qi, "rel": rel, "gold": gold, "ban": np.array(ban, dtype=int)})
    items.sort(key=lambda it: it["qid"])
    return ids, items


def rank(scores, doc_ids, excluded_ids, k=100):
    """scores: 1-D array over doc_ids. Returns top-k ids with exclusions removed."""
    order = (-scores).argsort()
    ex = set(excluded_ids)
    out = []
    for i in order:
        if doc_ids[i] not in ex:
            out.append(doc_ids[i])
            if len(out) == k:
                break
    return out


def ndcg(ranked, rel, k=10):
    dcg = sum((2 ** rel.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def recall(ranked, rel, k=100):
    pos = {d for d, r in rel.items() if r > 0}
    return len(pos & set(ranked[:k])) / len(pos) if pos else 0.0


def evaluate(run, qrels_name="qrels.tsv", task=None):
    """run: {qid: ranked doc ids}. Averages over queries that have qrels."""
    qrels = load_qrels(qrels_name, task)
    qs = [q for q in run if q in qrels]
    return {
        "n": len(qs),
        "ndcg@10": sum(ndcg(run[q], qrels[q]) for q in qs) / len(qs),
        "recall@100": sum(recall(run[q], qrels[q]) for q in qs) / len(qs),
    }
