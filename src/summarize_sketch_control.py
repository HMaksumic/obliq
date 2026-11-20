"""Validate saved dense-control runs and summarize fixed secondary analyses."""
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from common import evaluate, load, load_qrels, ndcg, rank
from score import rrf

ROOT = Path(__file__).resolve().parent.parent


def require_complete_experiment(experiment):
    expected_models = {"qwen", "obliq"}
    if set(experiment.get("models", {})) != expected_models:
        raise ValueError("Both qwen and obliq must finish before publishing the summary")
    for label, model in experiment["models"].items():
        if set(model.get("variants", {})) != {"baseline", "problem", "sketch"}:
            raise ValueError(f"Incomplete {label} variants; finish all three before publishing")


def main():
    experiment = json.loads((ROOT / "results/sketch_control.json").read_text())
    require_complete_experiment(experiment)
    corpus, queries, excluded = load()
    ids = [d["_id"] for d in corpus]
    doc_ids = set(ids)
    qids = {q["_id"] for q in queries}
    split = json.loads((ROOT / "rerank/split.json").read_text())
    gold = load_qrels()
    scopes = {"all": qids, "dev": set(split["dev"]), "test": set(split["test"])}
    output = {"note": "Fusion is a fixed secondary analysis; primary results remain sketch vs problem.",
              "models": {}}
    released_runs = {}
    lines = ["Fresh dense controls: gold metrics, no reranking",
             "system                         all NDCG  test NDCG  test R@100"]
    for label, model in experiment["models"].items():
        runs = {}
        out = {"macro_reasoning_group_ndcg": {}, "fusion": {}}
        for mode, record in model["variants"].items():
            path = ROOT / "runs/sketch_control" / label / f"{mode}_run.json"
            run = json.loads(path.read_text())
            assert set(run) == qids
            assert all(len(r) == 100 and len(set(r)) == 100 for r in run.values())
            assert all(not (set(r) & set(excluded[q])) for q, r in run.items())
            assert all(d in doc_ids for r in run.values() for d in r)
            runs[mode] = run
            released_runs[f"{label}/{mode}"] = run
            group_metrics = {}
            for scope, selected in scopes.items():
                subrun = {q: run[q] for q in sorted(selected)}
                actual = evaluate(subrun)
                expected = record["metrics"][scope]["gold"]
                assert abs(actual["ndcg@10"] - expected["ndcg@10"]) < 1e-12
                assert abs(actual["recall@100"] - expected["recall@100"]) < 1e-12
                groups = defaultdict(list)
                for q in sorted(selected):
                    key = tuple(sorted(set(gold[q]) | set(excluded[q])))
                    groups[key].append(ndcg(run[q], gold[q]))
                group_metrics[scope] = {"groups": len(groups),
                    "macro_ndcg@10": float(np.mean([np.mean(v) for v in groups.values()]))}
            out["macro_reasoning_group_ndcg"][mode] = group_metrics
            allm, testm = record["metrics"]["all"]["gold"], record["metrics"]["test"]["gold"]
            lines.append(f"{label + '/' + mode:30s} {allm['ndcg@10']:.6f}  "
                         f"{testm['ndcg@10']:.6f}   {testm['recall@100']:.6f}")
        # RRF k=60 is fixed in the original project. This uses two already
        # computed dense views and introduces no trained or selected weights.
        directory = ROOT / "runs/sketch_control" / label
        scores = rrf(np.load(directory / "baseline_scores.npy"),
                     np.load(directory / "sketch_scores.npy"))
        fusion = {q["_id"]: rank(scores[i], ids, excluded[q["_id"]]) for i, q in enumerate(queries)}
        released_runs[f"{label}/baseline_sketch_rrf"] = fusion
        for scope, selected in scopes.items():
            run = {q: fusion[q] for q in sorted(selected)}
            out["fusion"][scope] = {"gold": evaluate(run), "pooled": evaluate(run, "qrels_pool.tsv")}
        (directory / "baseline_sketch_rrf_run.json").write_text(json.dumps(fusion, indent=2) + "\n")
        a, t = out["fusion"]["all"]["gold"], out["fusion"]["test"]["gold"]
        lines.append(f"{label + '/baseline+sketch RRF':30s} {a['ndcg@10']:.6f}  "
                     f"{t['ndcg@10']:.6f}   {t['recall@100']:.6f}")
        output["models"][label] = out
    lines += ["", "Saved local references (not regenerated; no paired significance test available):",
              "taxonomy fusion                0.200     0.206      0.445",
              "taxonomy + reranker            0.221     0.229      0.445"]
    archive_path = ROOT / "results/sketch_control_runs.json.gz"
    archive_temporary = archive_path.with_suffix(archive_path.suffix + ".tmp")
    payload = json.dumps(released_runs, sort_keys=True, separators=(",", ":")).encode()
    with archive_temporary.open("wb") as destination:
        with gzip.GzipFile(filename="", mode="wb", fileobj=destination, mtime=0) as compressed:
            compressed.write(payload)
    with gzip.open(archive_temporary, "rt") as archived:
        assert json.load(archived) == released_runs
    archive_temporary.replace(archive_path)
    output["rankings_archive"] = {"path": str(archive_path.relative_to(ROOT)),
        "sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(), "runs": len(released_runs)}
    (ROOT / "results/sketch_control_analysis.json").write_text(json.dumps(output, indent=2) + "\n")
    text = "\n".join(lines) + "\n"
    (ROOT / "results/sketch_control_summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
