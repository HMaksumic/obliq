"""Shared data loading and evaluation for OBLIQ-Bench Math."""
import json
import math
import os
from collections import defaultdict
from pathlib import Path

TASK = os.environ.get("OBLIQ_TASK", "math")
DATA = Path(__file__).resolve().parent.parent / "data" / TASK


def load():
    corpus = [json.loads(l) for l in open(DATA / "corpus.jsonl")]
    queries = [json.loads(l) for l in open(DATA / "queries.jsonl")]
    ex = DATA / "per_query_excluded_ids.json"
    excluded = json.load(open(ex)) if ex.exists() else {}
    return corpus, queries, excluded


QUERY_HEAD = "Given the following mathematical problem:\n\n"
QUERY_TAIL = "\n\nFind other mathematical problems"


def query_problem(text):
    """Strip the benchmark's fixed instruction wrapper, leaving the query's problem."""
    assert text.startswith(QUERY_HEAD), text[:80]
    return text[len(QUERY_HEAD): text.rindex(QUERY_TAIL)]


def query_docs():
    """Queries as corpus-style docs ({_id, text}) holding just the problem."""
    _, queries, _ = load()
    return [{"_id": q["_id"], "text": query_problem(q["text"])} for q in queries]


def load_qrels(name="qrels.tsv"):
    qrels = defaultdict(dict)
    with open(DATA / name) as f:
        next(f)
        for line in f:
            q, d, s = line.rstrip("\n").split("\t")
            qrels[q][d] = int(s)
    return qrels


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


def evaluate(run, qrels_name="qrels.tsv"):
    """run: {qid: ranked doc ids}. Averages over queries that have qrels."""
    qrels = load_qrels(qrels_name)
    qs = [q for q in run if q in qrels]
    return {
        "n": len(qs),
        "ndcg@10": sum(ndcg(run[q], qrels[q]) for q in qs) / len(qs),
        "recall@100": sum(recall(run[q], qrels[q]) for q in qs) / len(qs),
    }
