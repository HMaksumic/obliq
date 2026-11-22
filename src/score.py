"""Rank fusion and run helpers shared by the Writing-Style scripts."""
import numpy as np

from common import rank


def ranks(S):
    """Per-query rank of every doc (0 = best)."""
    return (-S).argsort(1).argsort(1)


def rrf(*Ss, k=60):
    return sum(1.0 / (k + 1 + ranks(S)) for S in Ss)


def run_of(S, queries, doc_ids, excluded):
    return {q["_id"]: rank(S[i], doc_ids, excluded.get(q["_id"], [])) for i, q in enumerate(queries)}
