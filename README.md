# obliq-retrieval: Writing-Style

This repo works on the **Writing-Style** task of [OBLIQ-Bench](https://huggingface.co/datasets/dianetc/OBLIQ-Bench) (`analogues/writing`). Given one snippet, the task is to find the other snippets by the same author, whatever their topic. The corpus has 10,389 snippets and 512 queries, with 4-19 gold snippets per query (9 on average). The queries come from 55 authors, and only 513 documents are a query or gold snippet; the other 9,876 are filler ([results/artifact_audit.md](results/artifact_audit.md)). Relevance depends on an attribute the text never states (authorship), so topical retrieval fails.

Class project. Earlier work on three other OBLIQ-Bench tasks (Math, Twitter-Conflict, Congress) is in [`archive/`](archive/README.md).

## Where we are

nDCG@10 on the real queries. Baselines are from the OBLIQ-Bench paper and from OBLIQ-IR (arXiv 2609.29649). Our BM25 and dense reproductions match the paper.

| System | Queries | nDCG@10 | R@100 | API $/query |
|---|---|---|---|---|
| BM25 | 512 | .073 | .210 | 0 |
| Qwen3-Embedding-0.6B | 512 | .044 | .101 | 0 |
| *Paper: Gemini-Embedding-2* | 512 | *.164* | | |
| *Paper: GPT-5.2 agent* | 512 | *.061* | | |
| *OBLIQ-IR (fine-tuned 3B retriever + 27B reranker)* | 512 | *.211* | | |
| LUAR-MUD authorship encoder (first stage) | 512 | .207 | .376 | 0 |
| LUAR + aligned Sonnet listwise rerank of the top 50 (frozen run 1) | 512 | .360 | .376 | 0.077 |
| One-shot: Sonnet verdicts on the top 50 of robust Rocchio's space, no feedback (paired baseline, run 6) | 512 | .529 | .577 | ~0.09 |
| LUAR + verifier feedback loop, 50 verdicts (frozen run 2) | 512 | .562 | .617 | 0.086 |
| **Robust Rocchio feedback loop, 50 verdicts (frozen run 3)** | **512** | **.609** | **.678** | ~0.09 |

- **Current best: robust Rocchio** ([src/feedback.py](src/feedback.py)), selected on synthetic data only ([results/rocchio_lab.md](results/rocchio_lab.md)) and tested once on all 512 real queries ([results/run3_robust_FROZEN.md](results/run3_robust_FROZEN.md)). It changes the frozen loop in four ways aimed at Sonnet mistaking another author for the query's author: a CSLS hubness correction, a shrunk Rocchio weight when few positives are confirmed, a little Style-Embedding fused into LUAR, and five rounds of 10 verdicts instead of two of 25.
- **One-shot is the fair baseline** ([results/run6_oneshot_robust_FROZEN.md](results/run6_oneshot_robust_FROZEN.md)): robust Rocchio with the feedback switched off (`feedback.ONESHOT_B`: beta = gamma = 0). Same space, hubness correction, five calls of 10 and ranking rule, so it judges the top 50 of the static hub-corrected score, and the difference is the feedback alone.
- **All 512 queries, paired, 95% CIs resampling the 55 query authors:** robust - One-shot **+.080** [+.059, +.101] (better on 312 queries, worse on 93); robust - frozen loop +.047 [+.029, +.068]; frozen loop - One-shot +.032 [+.008, +.055].
- **Validity checks** ([results/run3_robust_FROZEN.md](results/run3_robust_FROZEN.md), [results/artifact_audit.md](results/artifact_audit.md)): no label leakage (with an uninformative verifier every arm falls to .02-.11) and no real data in selection. The gains hold with the 9,876 filler snippets removed, so they are authorship: robust - One-shot +.081 [+.061, +.100], robust - loop +.050 [+.032, +.070].
- **Run 2's .607 was its first 144 queries,** which are easier than average; on all 512 the frozen loop scores .562. On those same 144, robust Rocchio scores .657.
- **The comparison with run 1 (.360) is unpaired:** its per-query listwise results are not in this repo (next steps).
- The paper's oracle GPT-5.2 tournament scores .515; OBLIQ-IR, the best published system, .211.

## What we've learned

1. **The representation matters most, and LUAR-MUD is the best one we have.** A frozen authorship encoder (the teacher OBLIQ-IR distills from) matches OBLIQ-IR's full system on its own (.207 vs .211). Style-Embedding (.076), BM25 and generic dense embeddings are far behind. The order holds with feedback on the real queries: robust Rocchio scores .609 in LUAR-MUD space, .555 in LUAR-CRUD, .393 in StyleDistance, .288 in Style-Embedding and .239 in Qwen3-Embedding ([run 4](results/run4_luarcrud_FROZEN.md), [run 5](results/run5_embeddings_FROZEN.md)).
2. **LLM style descriptions hurt.** Haiku-written style descriptions score .015 alone on the synthetic set, and fusing them with LUAR lowers it from .271 to .131 (RRF) or .264 (light z-score sum). This was pre-registered in [results/PREDICTION_writing.md](results/PREDICTION_writing.md).
3. **The verifier must be told the actual criterion.** "Same author, judge style, ignore topic" beat a generic relevance prompt on 80 of 87 decided synthetic queries (+.073 [+.054, +.094]).
4. **Verifier feedback reaches past the first stage's top 50.** On real queries robust Rocchio found 60% of gold within 50 judgments, against 48% for One-shot with the same 50. It works because LUAR places an author's other posts near the ones Sonnet confirms.
5. **A learned per-query classifier adds nothing at this budget.** Logistic regression and Thompson sampling matched Rocchio in simulation but never beat it. With 4–6 confirmed positives per query, they reduce to roughly the same update.
6. **The synthetic set understates the real gain:** the frozen loop gained +.068 on synthetic eval and +.199 on run 2's real queries, both over judging raw LUAR's top 50 (run 2's baseline, before One-shot replaced it). The simulation also overestimates the loop slightly, because Sonnet's false alarms rise on candidates that resemble its earlier finds.

## Beyond Writing-Style

The frozen pipeline, untuned, on other data ([experiments/](experiments/README.md)). These compare robust Rocchio with judging LUAR's top 50 (the cascade), not with One-shot.

| Benchmark | Verifier | Queries | First stage | Cascade | Robust Rocchio | Robust - cascade |
|---|---|---|---|---|---|---|
| [AuthBench](results/authbench.md), English test subset | live Sonnet | 200 | .178 | .257 | .286 | +.029 [-.003, +.061] |
| [CrossNews](results/crossnews.md) subsample, 10 articles per journalist | live Sonnet | 399 | .185 | .337 | .384 | +.048 [+.033, +.062] |

nDCG@10, 95% CIs resampling authors (AuthBench has one per query). The gain is far smaller than on Writing-Style. On CrossNews, Sonnet's false-alarm rate on news prose was about twice its Writing-Style rate. In simulation, the feedback gain shrinks as the first stage gets stronger: on POJ-104 code clones it falls from +.13 MAP@R with UniXcoder to +.01 with Qwen3-Embedding, which is already near perfect (`results/codeclone_sim.txt`). On QUEST entity retrieval, it gives no reliable gain (`results/quest_sim.txt`).

## Evaluation protocol

- **Tune only on synthetic data.** The synthetic sets are built from the Blog Authorship Corpus by [src/synth_writing.py](src/synth_writing.py). `writing_synth2` (`--v2`) mirrors the real construction: each author's 10 posts are chosen to share little topic, and recurring names are scrubbed. Its 200 queries are split once (seed 0) into 100 tune and 100 eval.
- **Real queries are test-only.** Scripts refuse real queries without `--final`. Each real run uses a configuration frozen beforehand. Real Writing-Style has been scored by six frozen runs: the listwise rerank (run 1), the feedback loop (run 2, [results/qac_live_writing_FROZEN.md](results/qac_live_writing_FROZEN.md)), robust Rocchio (run 3), LUAR-CRUD (run 4), other embeddings (run 5) and the One-shot baseline (run 6).
- **Data already used:** all 512 real queries have been scored by runs 1-6, and the synthetic eval split by run 2's configuration. A changed method needs fresh tuning on synthetic data and its own frozen test, and a further real run is one more use of the same 512 queries. Report the number of real-query scorings when presenting results.
- **Statistics:** paired bootstrap over queries, 10,000 resamples, 95% CIs.

## Next steps

1. **Pair the run-1 comparison.** Run 1's per-query listwise results (`writing_big/writing/rerank_aligned_k50_sonnet.jsonl`) were produced on a GPU machine and are not in this repo. With them, the run-1 comparison can be paired at no API cost.
2. **Untested ideas** (tune on synthetic first, then freeze):
   - frontier-written example documents as extra positives before the first round;
   - live budgets other than 50;
   - one combined system: the loop for retrieval, then a listwise rerank of what it found;
   - lowering latency: robust Rocchio makes 5 Sonnet calls in sequence, where a one-shot rerank makes 1.

## Repository layout

| Path | Contents |
|---|---|
| [src/pipeline.py](src/pipeline.py) | **Entry point.** One command per step (below), plus `status` and `test` |
| [src/get_data.sh](src/get_data.sh) | Downloads real Writing-Style into `data/writing/` |
| [src/synth_writing.py](src/synth_writing.py) | Builds the synthetic sets `data/writing_synth/` and `data/writing_synth2/` (`--v2`) |
| [src/common.py](src/common.py) | Paths, data loading, per-query gold and metrics. `OBLIQ_TASK` picks `data/<task>/` (default `writing`) |
| [src/score.py](src/score.py) | Reciprocal-rank fusion and run helpers |
| [src/embed.py](src/embed.py) | First-stage encoders on CUDA, MPS or CPU (LUAR-MUD and LUAR-CRUD, Style-Embedding, StyleDistance, Qwen3-Embedding, multilingual-e5-large; revision-pinned): embeddings and score matrices |
| [src/baselines.py](src/baselines.py) | BM25 and Qwen3-Embedding-0.6B baselines |
| [src/writing_big.py](src/writing_big.py) | Run 1: listwise Sonnet rerank (Message Batches API), style-description and prompt ablations, eval |
| [src/verifier.py](src/verifier.py) | The live yes/no Sonnet verifier: prompt, verdict cache, budget cap, retries; OpenRouter, Prime Intellect or Anthropic API |
| [src/qac_sim.py](src/qac_sim.py) | Feedback-loop update rules, simulated verifier, tune/eval protocol, bootstrap |
| [src/rocchio_lab.py](src/rocchio_lab.py) | Selection of robust Rocchio on synthetic data, with a verifier noise model fitted to the pilot verdicts |
| [src/feedback.py](src/feedback.py) | Robust Rocchio (`CANDIDATE_B`) and the One-shot baseline (`ONESHOT_B`), as used in the live runs |
| [src/qac_live.py](src/qac_live.py) | Live runs 2-6: pilot, selection, synthetic eval, checkpointed real-query runs |
| [tests/test_pipeline.py](tests/test_pipeline.py) | Unit tests, plus regression tests that replay the live runs from the cached verdicts |
| [requirements.txt](requirements.txt) | Pinned dependencies |
| [experiments/](experiments/README.md) | Analyses and side studies: filler audit, embedding ablations, contamination probe, other benchmarks, figures |
| `synthetic/writing_synth*/` | Queries and qrels of the synthetic sets (the corpus is regenerated) |
| `results/` | Result tables, frozen configs (`*_FROZEN.md`, written before each real run) and run logs |
| `docs/` | Write-ups of the [verifier feedback loop](docs/verifier_feedback.md) and its [design](docs/feedback_loop_design.md), with figures |
| `archive/` | Math, Twitter-Conflict and Congress work, plus cross-task diagnostics (see [archive/README.md](archive/README.md)) |

Not committed (`.gitignore`): `data/`, `runs/` (embeddings, Sonnet verdict caches, per-query results) and the listwise reranker outputs in `writing_big/`.

## Reproducing

```bash
python -m venv .venv-qac && .venv-qac/bin/pip install -r requirements.txt
.venv-qac/bin/python src/pipeline.py status      # what is built, and how far each frozen run has got
```

Everything goes through [src/pipeline.py](src/pipeline.py). Steps default to the synthetic set (`writing_synth2`); `--real` selects the real queries, which every script still refuses to score without `--final`. Arguments after the step name go to the step's script, whose docstring lists them.

```bash
python src/pipeline.py data                    # data/writing/ and data/writing_synth2/ (byte-identical to the committed qrels)
python src/pipeline.py embed [--real]          # LUAR-MUD first stage; add `style` for Style-Embedding
python src/pipeline.py baselines [--real]      # BM25 and Qwen3-Embedding-0.6B

# run 1: listwise aligned rerank (ANTHROPIC_API_KEY); see the writing_big.py docstring
python src/pipeline.py listwise rerank-submit --variant aligned
python src/pipeline.py listwise rerank-collect --variant aligned
python src/pipeline.py listwise eval

# runs 2-6: verifier feedback loop (OPENROUTER_API_KEY by default; --backend prime with PRIME_API_KEY, or --backend anthropic)
python src/pipeline.py sim                                # simulated verifier, tune/eval protocol
python src/pipeline.py loop pilot --n 20 --max-usd 3      # live verifier on tune: error rates and cost
python src/pipeline.py loop select                        # pick and freeze the config (refuses once eval has run)
python src/pipeline.py loop run --max-usd 16              # synthetic eval split, once
python src/pipeline.py loop final --final --max-usd <cap> # real queries; resumes from checkpoints
python src/pipeline.py loop final --final --report-only   # rescore the real checkpoints, no API calls
python src/pipeline.py loop robust --final --backend prime --max-usd <cap>   # run 3: robust Rocchio vs loop vs cascade
python src/pipeline.py loop crud --final --backend prime --max-usd <cap>     # run 4: robust Rocchio in LUAR-CRUD space
python src/pipeline.py loop embed5 --rep style --final --backend prime --max-usd <cap>  # run 5: also styledistance, qwen3
python src/pipeline.py loop oneshot --final --backend prime --max-usd <cap>  # run 6: One-shot baseline; --report-only rescores

python src/pipeline.py test                    # unit tests; the regression ones replay the live runs offline
```

Runs 3-6 need run 3's embeddings: `embed --real luar style` (and `luar_crud`, `styledistance`, `qwen3` for runs 4-5). The laptop environment above (Apple MPS) reproduces every feedback-loop result; LUAR-MUD embeddings come out bit-identical. Run 1 and the dense baseline were run on the GPU machine (`.venv`: torch 2.14.1+cu126, sentence-transformers 6.2.0, anthropic 2.3.0), whose per-query rerank outputs are not in this repo.

## Caveats

- **Sonnet may know some of the authors.** In a small probe it named 7 of 10 real Writing-Style authors consistently, mostly from recalled posts and personal details rather than style ([results/author_recognition_probe.md](results/author_recognition_probe.md)). Some same-author verdicts may rest on that recall, so the real-query gains may not transfer to unseen authors. On CrossNews and AuthBench the gains were smaller.
- **Two backends for the same model:** the first 144 real queries were judged through OpenRouter and the other 368 through Prime Intellect. Sonnet missed 6.2% of gold through the first and 12.4% through the second, with equal false alarms. Paired comparisons share a backend within each part, but absolute scores mix the two ([results/run3_robust_FROZEN.md](results/run3_robust_FROZEN.md)).
- **Run 1 uses a different verifier format:** it ranks the top 50 in one listwise call, while runs 2-6 ask for yes/no verdicts.
- **Every result is a single run,** so there is no estimate of run-to-run variance from LLM sampling.
- **The gains need a frontier model at query time.** Without one, LUAR alone (.207) is level with OBLIQ-IR (.211).
