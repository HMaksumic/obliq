# Experiments

Analyses and side studies around the Writing-Style pipeline in [`src/`](../src). None of them is needed to reproduce the main results. Each script imports the pipeline modules from `src/`, reads and writes the same `data/`, `runs/` and `results/` folders, and lists its commands in its docstring. Run them from the repo root, e.g. `python experiments/artifact_audit.py`.

## Writing-Style analyses

| Script | Question | Write-up |
|---|---|---|
| [artifact_audit.py](artifact_audit.py) | Is the loop's gain authorship, or separating query and gold snippets from filler? Replays run 3 from cached verdicts, no API calls | [results/artifact_audit.md](../results/artifact_audit.md) |
| [embedding_ablation.py](embedding_ablation.py) | How much of the gain needs an authorship encoder? Every arm in LUAR-MUD and in Qwen3-Embedding space | [results/embedding_ablation.md](../results/embedding_ablation.md) |
| [attribute_encoding.py](attribute_encoding.py) | Does Rocchio need the task's latent attribute encoded in the space? Math and Writing, several spaces each | [results/PREDICTION_attribute_encoding.md](../results/PREDICTION_attribute_encoding.md), `results/attribute_encoding*.txt` |
| [math_embed.py](math_embed.py) | Extra Math embedding spaces for `attribute_encoding.py` | as above |
| [gold_clusters.py](gold_clusters.py) | How tightly does gold cluster in the space Rocchio runs in? PCA and t-SNE figures | `results/gold_clusters_*.png` |
| [author_recognition_probe.py](author_recognition_probe.py) | Does Sonnet recognise the real Writing-Style authors? A small contamination probe | [results/author_recognition_probe.md](../results/author_recognition_probe.md) |

## Other benchmarks

The frozen robust Rocchio pipeline, run without tuning on other authorship data (live verifier), or simulated on retrieval tasks of a different kind.

| Script | Benchmark | Write-up |
|---|---|---|
| [authbench.py](authbench.py) | AuthBench, English test subset, 200 queries, live | [results/authbench.md](../results/authbench.md) |
| [authbench_clusters.py](authbench_clusters.py), [authbench_e5_sim.py](authbench_e5_sim.py) | AuthBench: query-to-positive geometry, and a simulated run in multilingual-e5-large space | [results/authbench.md](../results/authbench.md) |
| [crossnews_screen.py](crossnews_screen.py) | CrossNews subsample, simulated screen before the live run | `results/crossnews_screen.txt` |
| [crossnews.py](crossnews.py) | CrossNews subsample, 399 queries, live | [results/crossnews.md](../results/crossnews.md) |
| [codeclone.py](codeclone.py), [codeclone.sbatch](codeclone.sbatch) | POJ-104 code clones, simulated verifier; the Slurm job embeds with GPU encoders | `results/codeclone_sim.txt` |
| [quest_screen.py](quest_screen.py), [quest_sim.py](quest_sim.py) | QUEST entity retrieval, zero-shot screen and simulated loop | `results/quest_screen.txt`, `results/quest_sim.txt` |

## Figures

| Script | Output |
|---|---|
| [plot_robust_real_runs.py](plot_robust_real_runs.py) | `results/robust_real_runs.png`: LUAR alone vs robust Rocchio on Writing-Style, AuthBench and CrossNews |
| [plot_rocchio_embeddings.py](plot_rocchio_embeddings.py) | `results/rocchio_by_embedding_writing.png`: robust Rocchio per embedding (runs 3-5) |
| [plot_verifier_curve.py](plot_verifier_curve.py) | `docs/img/verifier_curve.png`, `docs/img/verifier_errors.png` |

## Note on older records

These scripts lived in `src/` until 2026-12-08 and were moved here without changing what they compute. Records written before the move (the "Code:" and "Command:" lines in `results/*.md`) name them by their old paths, e.g. `src/authbench.py` or `python authbench.py` run from `src/`. They are left as written.
