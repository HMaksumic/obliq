"""Compare dense embeddings of problems and the exact saved annotator inputs.

Run from the repo root. Uses pinned local/public checkpoints, never generates
sketches or invokes a paid API. Embeddings are checkpointed for offline resume.
"""
import argparse
from collections import defaultdict
import gc
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import time

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / ".hf"))
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.65")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.85")

import numpy as np
import pytrec_eval
import torch
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer, models

from annotate import doc_text
from common import evaluate, load, load_qrels, ndcg, query_problem, rank

CHECKPOINTS = {
    "qwen": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"),
    "obliq": ("DataScience-UIBK/OBLIQ-IR-3B-LoRA", "2913188919cf2acf22d9afbdc43a76be913a251f"),
    "base": ("nvidia/llama-nv-embed-reasoning-3b", "ca4de70043881020b683a6556ce1d73fa7702345"),
}
MODES = {"baseline", "problem", "sketch"}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def snapshot(key):
    name, revision = CHECKPOINTS[key]
    return Path(snapshot_download(name, revision=revision, token=False,
        allow_patterns=["*.json", "*.safetensors", "*.py", "*.txt", "*.model"], max_workers=3))


def load_encoder(label, device, obliq_dtype="bfloat16"):
    dtype = torch.float16 if label == "qwen" else getattr(torch, obliq_dtype)
    path = snapshot(label)
    if label == "qwen":
        encoder = SentenceTransformer(str(path), device=device,
            model_kwargs={"torch_dtype": dtype, "attn_implementation": "sdpa"})
        prefixes = {"queries": encoder.prompts["query"], "documents": ""}
    else:
        base = snapshot("base")
        transformer = models.Transformer(str(base), max_seq_length=8192,
            model_args={"torch_dtype": dtype, "trust_remote_code": True,
                        "attn_implementation": "sdpa"},
            tokenizer_args={"trust_remote_code": True},
            config_args={"trust_remote_code": True})
        # Upstream's reproduction recipe loads this adapter onto the base model;
        # keeping it unmerged avoids the documented bf16 merge discrepancy.
        transformer.auto_model.load_adapter(str(path))
        encoder = SentenceTransformer(modules=[transformer,
            models.Pooling(transformer.get_word_embedding_dimension(), pooling_mode="mean"),
            models.Normalize()], device=device)
        prefixes = {"queries": "query: ", "documents": "passage: "}
    encoder.eval()
    encoder[0].auto_model.config.use_cache = False
    return encoder, dtype, prefixes


def token_lengths(encoder, texts):
    lengths = []
    for start in range(0, len(texts), 128):
        tokens = encoder.tokenizer(texts[start:start + 128], truncation=False,
                                   padding=False, return_length=True)
        lengths.extend(tokens["length"])
    return np.asarray(lengths)


def embed(encoder, label, role, texts, cap, dtype, args):
    encoder.max_seq_length = cap
    lengths = token_lengths(encoder, texts)
    description = {"model": CHECKPOINTS[label], "base": CHECKPOINTS["base"] if label == "obliq" else None,
        "role": role, "input_sha256": digest(texts), "max_tokens": cap,
        "dtype": str(dtype), "device": args.device,
        "packages": {n: version(n) for n in ("torch", "transformers", "sentence-transformers", "peft")}}
    directory = args.out_dir / "embeddings" / label / digest(description)[:16]
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "inputs.json", description)
    path = directory / "vectors.npy"
    shape = (len(texts), encoder.get_sentence_embedding_dimension())
    if path.exists():
        vectors = np.load(path, mmap_mode="r+")
        if vectors.shape != shape:
            raise ValueError(f"Wrong cached shape: {path}")
    else:
        vectors = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)
        vectors[:] = np.nan
        vectors.flush()
    pending = [int(i) for i in np.argsort(lengths, kind="stable") if not np.isfinite(vectors[i]).all()]
    started, position, batch_limit = time.monotonic(), 0, args.batch_size
    last_log = started
    while position < len(pending):
        longest, selected = 0, []
        for i in pending[position:position + batch_limit]:
            longest = max(longest, min(int(lengths[i]), cap))
            if selected and longest * (len(selected) + 1) > args.token_budget:
                break
            selected.append(i)
        try:
            encoded = encoder.encode([texts[i] for i in selected], batch_size=len(selected),
                prompt="", normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
            encoded = encoded.astype(np.float32)
            if not np.isfinite(encoded).all():
                raise ValueError(f"Non-finite embeddings: {label}/{role}")
            encoded /= np.linalg.norm(encoded, axis=1, keepdims=True)
            vectors[selected] = encoded
            position += len(selected)
            if args.device == "mps":
                # The shared 16 GB Mac must retain room for host memory. Dynamic
                # sequence shapes otherwise retain several GB of unused buffers.
                torch.mps.empty_cache()
        except RuntimeError as error:
            if "out of memory" not in str(error).lower() or len(selected) == 1:
                raise
            batch_limit = max(1, len(selected) // 2)
            gc.collect()
            if args.device == "mps":
                torch.mps.empty_cache()
            print(f"OOM: reducing batch limit to {batch_limit}", flush=True)
            continue
        now = time.monotonic()
        if now - last_log >= 20 or position == len(pending):
            vectors.flush()
            memory = (f", GPU allocated={torch.mps.current_allocated_memory()/1e9:.2f} GB"
                      f", driver={torch.mps.driver_allocated_memory()/1e9:.2f} GB"
                      if args.device == "mps" else "")
            print(f"{label}/{role}: {len(texts)-len(pending)+position}/{len(texts)} "
                  f"complete, new {position/(now-started):.2f} texts/s{memory}", flush=True)
            last_log = now
    vectors.flush()
    if not np.isfinite(vectors).all():
        raise ValueError(f"Incomplete embeddings: {path}")
    stats = {"path": str(path.relative_to(ROOT)), "input_sha256": description["input_sha256"],
        "shape": list(shape), "max_tokens": cap, "max_input_tokens": int(lengths.max()),
        "p95_input_tokens": float(np.percentile(lengths, 95)), "truncated_inputs": int((lengths > cap).sum()),
        "newly_encoded": len(pending), "resumed_rows": len(texts) - len(pending),
        "requested_batch_size_limit": args.batch_size, "padded_token_budget": args.token_budget,
        "seconds_this_run": time.monotonic() - started}
    return vectors, stats


def metrics(run, split):
    scopes = {"all": set(run), "dev": set(split["dev"]), "test": set(split["test"])}
    output = {}
    for name, qids in scopes.items():
        selected = {q: run[q] for q in qids}
        output[name] = {"gold": evaluate(selected), "pooled": evaluate(selected, "qrels_pool.tsv")}
    trec_run = {q: {d: float(len(ids) - i) for i, d in enumerate(ids)} for q, ids in run.items()}
    max_error = 0.0
    for name in ("qrels.tsv", "qrels_pool.tsv"):
        qrels = load_qrels(name)
        reference = pytrec_eval.RelevanceEvaluator(dict(qrels), {"ndcg_cut_10", "recall_100"}).evaluate(trec_run)
        max_error = max(max_error, max(abs(ndcg(run[q], qrels[q]) - r["ndcg_cut_10"])
                                      for q, r in reference.items()))
    if max_error > 1e-12:
        raise ValueError(f"Metric mismatch: {max_error}")
    output["max_ndcg_error_vs_trec_eval"] = max_error
    return output


def paired(new, old, qrels, excluded, qids):
    qids = sorted(qids)
    delta = np.array([ndcg(new[q], qrels[q]) - ndcg(old[q], qrels[q]) for q in qids])
    rng = np.random.default_rng(0)
    means = rng.choice(delta, (10000, len(delta))).mean(axis=1)
    groups = defaultdict(list)
    for i, q in enumerate(qids):
        groups[tuple(sorted(set(qrels[q]) | set(excluded[q])))].append(i)
    indices = list(groups.values())
    sums = np.array([delta[g].sum() for g in indices])
    counts = np.array([len(g) for g in indices])
    samples = rng.integers(len(indices), size=(10000, len(indices)))
    clustered = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)
    return {"queries": len(delta), "gold_groups": len(groups), "mean_delta": float(delta.mean()),
        "query_bootstrap_95ci": np.percentile(means, [2.5, 97.5]).tolist(),
        "cluster_bootstrap_95ci": np.percentile(clustered, [2.5, 97.5]).tolist(),
        "wins": int((delta > 1e-9).sum()), "losses": int((delta < -1e-9).sum())}


def merge_model_result(previous, settings, selected_modes):
    """Keep completed variants when a compatible model is rerun selectively."""
    compatible = all(previous.get(key) == settings[key] for key in ("dtype", "prefixes"))
    if previous.get("variants") and not compatible and set(selected_modes) != MODES:
        raise ValueError("Model dtype or prefixes changed; rerun all three modes together")
    result = {**previous, **settings,
              "variants": dict(previous.get("variants", {})) if compatible else {}}
    result.pop("sketch_vs_problem", None)
    return result


def main(args):
    torch.manual_seed(0)
    torch.set_num_threads(6)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    corpus, queries, excluded = load()
    split = json.loads((ROOT / "rerank/split.json").read_text())
    ids = [d["_id"] for d in corpus]
    query_docs = [{"_id": q["_id"], "text": query_problem(q["text"])} for q in queries]
    sketches = {r["_id"]: r["sketch"] for r in map(json.loads, (ROOT / "sketches/sketches.jsonl").open())}
    query_sketches = {r["_id"]: r["sketch"] for r in map(json.loads, (ROOT / "sketches/query_sketches.jsonl").open())}
    inputs = {
        "baseline": ([d["text"] for d in corpus], [q["text"] for q in queries]),
        "problem": ([doc_text(d, None) for d in corpus], [doc_text(q, None) for q in query_docs]),
        "sketch": ([doc_text(d, sketches.get(d["_id"])) for d in corpus],
                   [doc_text(q, query_sketches.get(q["_id"])) for q in query_docs]),
    }
    result_path = ROOT / "results/sketch_control.json"
    output = json.loads(result_path.read_text()) if result_path.exists() else {}
    output.update({"experiment": "Dense retrieval with identical saved annotator text; no reranking",
        "checkpoints": CHECKPOINTS, "device": args.device, "platform": platform.platform(),
        "packages": {n: version(n) for n in ("torch", "transformers", "sentence-transformers", "peft", "numpy")},
        "corpus": len(corpus), "queries": len(queries),
        "missing_corpus_sketches": [d["_id"] for d in corpus if d["_id"] not in sketches],
        "missing_query_sketches": [q["_id"] for q in queries if q["_id"] not in query_sketches],
        "matched_text_max_tokens": args.max_tokens,
        "mps_memory_environment": {key: os.environ.get(key) for key in
            ("PYTORCH_MPS_LOW_WATERMARK_RATIO", "PYTORCH_MPS_HIGH_WATERMARK_RATIO")},
        "data_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [ROOT / "data/math" / n for n in ("corpus.jsonl", "queries.jsonl", "qrels.tsv", "qrels_pool.tsv", "per_query_excluded_ids.json")]
            + [ROOT / "sketches/sketches.jsonl", ROOT / "sketches/query_sketches.jsonl", ROOT / "rerank/split.json"]}})
    output.setdefault("models", {})
    for label in args.models:
        started = time.monotonic()
        print(f"Loading {label} on {args.device}", flush=True)
        encoder, dtype, prefixes = load_encoder(label, args.device, args.obliq_dtype)
        print(f"Loaded {label}: dimension={encoder.get_sentence_embedding_dimension()}, dtype={dtype}", flush=True)
        if args.smoke:
            for role, prefix in prefixes.items():
                example = [prefix + s for s in inputs["sketch"][0 if role == "documents" else 1][:2]]
                value = encoder.encode(example, batch_size=2, prompt="", normalize_embeddings=True,
                                       convert_to_numpy=True, show_progress_bar=False)
                print(f"SMOKE {label}/{role}: shape={value.shape}, finite={np.isfinite(value).all()}", flush=True)
            del encoder
            gc.collect()
            if args.device == "mps":
                torch.mps.empty_cache()
            continue
        model_result = merge_model_result(output["models"].get(label, {}),
            {"dtype": str(dtype), "prefixes": prefixes,
             "batch_size_limit": args.batch_size, "padded_token_budget": args.token_budget}, args.modes)
        output["models"][label] = model_result
        runs = {}
        for mode, record in model_result["variants"].items():
            if mode in args.modes:
                continue
            for role, texts in zip(("documents", "queries"), inputs[mode]):
                cap = (32768 if label == "qwen" else (1024 if role == "documents" else 512))
                if mode != "baseline":
                    cap = args.max_tokens
                if (record[role]["input_sha256"] != digest([prefixes[role] + t for t in texts])
                        or record[role]["max_tokens"] != cap):
                    raise ValueError(f"Inputs changed for retained {label}/{mode}; include it in --modes")
            path = args.out_dir / label / f"{mode}_run.json"
            if not path.exists():
                raise ValueError(f"Missing retained ranking {path}; include {mode} in --modes")
            runs[mode] = json.loads(path.read_text())
        for mode in args.modes:
            dtexts, qtexts = inputs[mode]
            dcap, qcap = (32768, 32768) if label == "qwen" else (1024, 512)
            if mode != "baseline":
                dcap = qcap = args.max_tokens
            D, ds = embed(encoder, label, f"{mode}/documents",
                [prefixes["documents"] + t for t in dtexts], dcap, dtype, args)
            Q, qs = embed(encoder, label, f"{mode}/queries",
                [prefixes["queries"] + t for t in qtexts], qcap, dtype, args)
            scores = np.asarray(Q) @ np.asarray(D).T
            if not np.isfinite(scores).all():
                raise ValueError(f"Non-finite scores: {label}/{mode}")
            run = {q["_id"]: rank(scores[i], ids, excluded[q["_id"]]) for i, q in enumerate(queries)}
            if any(len(r) != 100 for r in run.values()):
                raise ValueError("Every query must have 100 allowed results")
            directory = args.out_dir / label
            directory.mkdir(parents=True, exist_ok=True)
            np.save(directory / f"{mode}_scores.npy", scores)
            write_json(directory / f"{mode}_run.json", run)
            runs[mode] = run
            model_result["variants"][mode] = {"documents": ds, "queries": qs, "metrics": metrics(run, split)}
            print(label, mode, json.dumps(model_result["variants"][mode]["metrics"]), flush=True)
            write_json(result_path, output)
        if "problem" in runs and "sketch" in runs:
            model_result["sketch_vs_problem"] = {scope: paired(runs["sketch"], runs["problem"],
                load_qrels(), excluded, split[scope]) for scope in ("dev", "test")}
        model_result["elapsed_seconds_this_run"] = time.monotonic() - started
        write_json(result_path, output)
        del encoder
        gc.collect()
        if args.device == "mps":
            torch.mps.empty_cache()
    print(f"Finished. Results: {result_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=("qwen", "obliq"), default=["qwen", "obliq"])
    parser.add_argument("--modes", nargs="+", choices=("baseline", "problem", "sketch"), default=["baseline", "problem", "sketch"])
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--token-budget", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--obliq-dtype", choices=("float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs/sketch_control")
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args())
