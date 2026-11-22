"""CPU-only reproduction audit; leaves the experiment's existing runs untouched.

    python src/audit_reproduction.py --download

Downloads pinned Math data and released OBLIQ-IR references to an ignored cache.
Subsequent runs work offline. Scores ordered document IDs, never rounded scores.
"""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
from urllib.request import urlopen

import bm25s
import numpy as np
import pytrec_eval
from rank_bm25 import BM25Okapi
import Stemmer

import common

ROOT = Path(__file__).resolve().parent.parent
BENCH_REV = "4ebee29f68ceeb62ca00bd73d5478acdd3cd7764"
INITIAL_BENCH_REV = "4d91ce18fa53c95e0271186572cace90b8ccce0d"
IR_DATA_REV = "538b115c62cb94dcff516ed0919380547250a352"
IR_CODE_REV = "d67853c763e8b0a57a0ae1ea28f267bb5bf58767"
BENCH_URL = f"https://huggingface.co/datasets/dianetc/OBLIQ-Bench/resolve/{BENCH_REV}/analogues/math"
IR_URL = f"https://huggingface.co/datasets/DataScience-UIBK/OBLIQ-IR-Data/resolve/{IR_DATA_REV}/data"
DATA_FILES = ("corpus.jsonl", "queries.jsonl", "qrels.tsv", "qrels_pool.tsv",
              "per_query_excluded_ids.json")
RUN_NAMES = ("obliq_ir_dense", "obliq_ir_dense_top1000", "obliq_ir_tourrank")


def sources():
    out = {}
    for name in DATA_FILES:
        folder = "corpus" if name == "corpus.jsonl" else "queries+qrels"
        out[f"math/{name}"] = f"{BENCH_URL}/{folder}/{name}"
        out[f"initial_release/{name}"] = out[f"math/{name}"].replace(BENCH_REV, INITIAL_BENCH_REV)
    for name in RUN_NAMES:
        out[f"reference/{name}.jsonl"] = f"{IR_URL}/runs/{name}/math.jsonl"
    for name in ("obliq_ir_dense", "obliq_ir_tourrank"):
        out[f"reference/{name}.json"] = f"{IR_URL}/results/{name}.json"
    return out


def download(cache):
    for relative, url in sources().items():
        path = cache / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=60) as response:
            content = response.read()
        path.write_bytes(content)
        print(f"downloaded {relative}: {len(content)} bytes", flush=True)


def fingerprint(path, url):
    content = path.read_bytes()
    return {"url": url, "bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest()}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main(args):
    if args.download:
        download(args.cache)
    common.DATA = args.cache / "math"
    corpus, queries, excluded = common.load()
    doc_ids = [d["_id"] for d in corpus]
    qids = {q["_id"] for q in queries}
    docs = {d["_id"]: d for d in corpus}
    gold, pool = common.load_qrels(), common.load_qrels("qrels_pool.tsv")
    split = json.loads((ROOT / "rerank/split.json").read_text())
    require(len(docs) == len(corpus), "Duplicate corpus IDs")
    require(len(qids) == len(queries), "Duplicate query IDs")
    require(set(gold) == set(pool) == qids, "Query coverage differs between data and qrels")
    require(set(split["dev"]) | set(split["test"]) == qids, "Incomplete dev/test split")
    require(not set(split["dev"]) & set(split["test"]), "Dev/test overlap")
    require(all(d in docs for rel in pool.values() for d in rel), "Qrels reference absent documents")
    require(all(pool[q].get(d) == v for q, rel in gold.items() for d, v in rel.items()),
            "Pooled labels do not preserve gold labels")
    require(not any(d in excluded.get(q, []) for q, rel in gold.items() for d in rel),
            "Excluded documents overlap gold labels")

    scopes = {"all": qids, "dev": set(split["dev"]), "test": set(split["test"])}
    metric_errors = []

    def measure(run):
        require(set(run) == qids, "Run does not cover all queries")
        require(all(len(r) == len(set(r)) for r in run.values()), "Repeated document in run")
        summary = {}
        for scope, selected in scopes.items():
            subrun = {q: r for q, r in run.items() if q in selected}
            summary[scope] = {"gold": common.evaluate(subrun),
                              "pooled": common.evaluate(subrun, "qrels_pool.tsv")}
        # Strictly decreasing synthetic scores preserve the supplied order and avoid
        # trec_eval's tie rules changing a run whose stored scores were rounded.
        trec_run = {q: {d: float(len(r) - i) for i, d in enumerate(r)} for q, r in run.items()}
        for rel in (gold, pool):
            checked = pytrec_eval.RelevanceEvaluator(
                dict(rel), {"ndcg_cut_10", "recall_100"}).evaluate(trec_run)
            error = max(max(abs(common.ndcg(run[q], rel[q]) - m["ndcg_cut_10"]),
                            abs(common.recall(run[q], rel[q]) - m["recall_100"]))
                        for q, m in checked.items())
            require(error < 1e-12, f"Metric discrepancy vs trec_eval: {error}")
            metric_errors.append(error)
        return summary

    def run_of(scores, mask=True, reverse=False):
        if not reverse:
            return {q["_id"]: common.rank(scores[i], doc_ids,
                    excluded.get(q["_id"], []) if mask else []) for i, q in enumerate(queries)}
        return {q["_id"]: [doc_ids[j] for j in scores[i].argsort()[::-1]
                if not mask or doc_ids[j] not in excluded.get(q["_id"], [])][:100]
                for i, q in enumerate(queries)}

    results, diagnostics = [], []

    def record(name, scores):
        metrics = measure(run_of(scores))
        results.append({"variant": name, "metrics": metrics})
        m = metrics["all"]["gold"]
        print(f"{name:48s} NDCG@10={m['ndcg@10']:.6f} R@100={m['recall@100']:.6f}", flush=True)

    texts = [d["text"] for d in corpus]
    qtexts = {"full": [q["text"] for q in queries],
              "problem": [common.query_problem(q["text"]) for q in queries]}
    stemmer = Stemmer.Stemmer("english")
    repo_kwargs = dict(stopwords="en", stemmer=stemmer, show_progress=False)
    repo_tokens = lambda s: bm25s.tokenize([s], return_ids=False, **repo_kwargs)[0]
    tokenizers = {
        "split": str.split,
        "split_space": lambda s: s.split(" "),
        "lower_split": lambda s: s.lower().split(),
        "lower_split_space": lambda s: s.lower().split(" "),
        "lower_regex1": lambda s: re.findall(r"\b\w+\b", s.lower()),
        "lower_regex2": lambda s: re.findall(r"\b\w\w+\b", s.lower()),
        "repo_tokens": repo_tokens,
    }
    for name, tokenize in tokenizers.items():
        retriever = BM25Okapi([tokenize(s) for s in texts])
        for form, qs in qtexts.items():
            scores = np.stack([retriever.get_scores(tokenize(q)) for q in qs])
            record(f"rank_bm25/{name}/{form}", scores)
            if form == "full":
                diagnostics.append({"variant": name,
                                    "without_exclusions": measure(run_of(scores, mask=False)),
                                    "reverse_argsort": measure(run_of(scores, reverse=True))})

    configs = [("repo", "en", True, r"(?u)\b\w\w+\b", "lucene"),
               ("repo", "en", True, r"(?u)\b\w\w+\b", "robertson"),
               ("no_stemming", "en", False, r"(?u)\b\w\w+\b", "lucene"),
               ("no_stopwords", [], True, r"(?u)\b\w\w+\b", "lucene"),
               ("neither", [], False, r"(?u)\b\w\w+\b", "lucene"),
               ("one_char_tokens", [], False, r"(?u)\b\w+\b", "lucene")]
    for name, stop, stem, pattern, method in configs:
        kwargs = dict(stopwords=stop, stemmer=stemmer if stem else None,
                      token_pattern=pattern, show_progress=False)
        retriever = bm25s.BM25(method=method)
        retriever.index(bm25s.tokenize(texts, **kwargs), show_progress=False)
        for form, qs in qtexts.items():
            tokens = bm25s.tokenize(qs, return_ids=False, **kwargs)
            record(f"bm25s/{name}/{method}/{form}",
                   np.stack([retriever.get_scores(q) for q in tokens]))

    references, raw_runs = {}, {}
    for name in RUN_NAMES:
        rows = [json.loads(line) for line in (args.cache / "reference" / f"{name}.jsonl").read_text().splitlines()]
        require(len(rows) == len(queries), f"Wrong query count in {name}")
        raw = {r["qid"]: [d[0] for d in r["topk"]] for r in rows}
        require(all(d in docs for r in raw.values() for d in r), f"Unknown document in {name}")
        run = {q: [d for d in r if d not in excluded.get(q, [])] for q, r in raw.items()}
        metrics = measure(run)
        entry = {"metrics": metrics,
                 "raw_lengths": dict(Counter(map(len, raw.values()))),
                 "masked_lengths": dict(Counter(map(len, run.values())))}
        summary_path = args.cache / "reference" / f"{name}.json"
        if summary_path.exists():
            published = json.loads(summary_path.read_text())["math"]
            entry["released_summary_math"] = published
            entry["summary_ndcg_matches_raw_run"] = abs(
                published["ndcg@10_gold"] - metrics["all"]["gold"]["ndcg@10"]) < 1e-12
        references[name] = entry
        raw_runs[name] = raw

    small, large, reranked = (raw_runs[n] for n in RUN_NAMES)
    artifact_coverage = {}
    for filename in ("grades_nosketch.json", "grades_sketch.json", "grade-tax.jsonl"):
        path = ROOT / "rerank" / filename
        if path.suffix == ".json":
            grades = json.loads(path.read_text())
        else:
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            grades = {r["qid"].split("#")[0]: r["grades"] for r in rows if "grades" in r}
        artifact_coverage[filename] = {
            "queries": len(grades), "candidate_counts": dict(Counter(map(len, grades.values()))),
            "excluded_candidates": sum(d in excluded.get(q, []) for q, g in grades.items() for d in g)}

    output = {
        "benchmark_revision": BENCH_REV, "obliq_ir_data_revision": IR_DATA_REV,
        "initial_benchmark_revision": INITIAL_BENCH_REV,
        "inspected_obliq_ir_code_revision": IR_CODE_REV,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "packages": {name: version(name) for name in
                                     ("numpy", "scipy", "bm25s", "PyStemmer", "rank_bm25", "pytrec-eval-terrier")}},
        "input_files": {path: fingerprint(args.cache / path, url) for path, url in sources().items()},
        "benchmark_files_identical_to_initial_release": {
            name: (args.cache / "math" / name).read_bytes() ==
                  (args.cache / "initial_release" / name).read_bytes() for name in DATA_FILES},
        "data": {"corpus": len(corpus), "queries": len(queries),
                 "gold_pairs": sum(map(len, gold.values())), "pooled_pairs": sum(map(len, pool.values())),
                 "gold_grades": dict(Counter(v for r in gold.values() for v in r.values())),
                 "pooled_grades": dict(Counter(v for r in pool.values() for v in r.values())),
                 "excluded_counts": dict(Counter(map(len, excluded.values()))),
                 "source_text_matches": sum(common.query_problem(q["text"]).strip() ==
                     docs[excluded[q["_id"]][0]]["text"].strip() for q in queries),
                 "split_sizes": {k: len(v) for k, v in split.items()}},
        "bm25": results, "bm25_diagnostics": diagnostics, "obliq_ir": references,
        "reference_consistency": {
            "dense100_vs_dense1000_identical_raw_top10_queries": sum(small[q][:10] == large[q][:10] for q in qids),
            "dense100_vs_dense1000_identical_raw_top100_sets": sum(set(small[q]) == set(large[q][:100]) for q in qids),
            "dense_vs_tourrank_identical_candidate_sets": sum(set(small[q]) == set(reranked[q]) for q in qids)},
        "max_per_query_metric_error_vs_trec_eval": max(metric_errors),
        "saved_grade_coverage": artifact_coverage,
        "local_missing_artifacts": [p for p in ("annotations/qwen3-8b_nosketch.npy",
            "annotations/q_qwen3-8b_nosketch.npy", "annotations/qwen3-8b_tax.npy",
            "annotations/q_qwen3-8b_tax.npy", "runs/qwen3-0.6b_scores.npy") if not (ROOT / p).exists()],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n")
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "runs/reproduction_audit/inputs")
    parser.add_argument("--out", type=Path, default=ROOT / "results/reproduction_audit.json")
    parser.add_argument("--download", action="store_true", help="Fetch pinned public inputs before running")
    main(parser.parse_args())
