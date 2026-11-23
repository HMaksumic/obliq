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
| LUAR + yes/no Sonnet verdicts on the top 50 ("cascade", paired baseline) | 512 | .382 | .388 | 0.086 |
| LUAR + verifier feedback loop, 50 verdicts (frozen run 2) | 512 | .562 | .617 | 0.086 |
| **Robust Rocchio feedback loop, 50 verdicts (frozen run 3)** | **512** | **.609** | **.678** | ~0.09 |

- **Current best: robust Rocchio** ([src/feedback.py](src/feedback.py)), selected on synthetic data only ([results/rocchio_lab.md](results/rocchio_lab.md)) and tested once on all 512 real queries ([results/run3_robust_FROZEN.md](results/run3_robust_FROZEN.md)). It changes the frozen loop in four ways aimed at Sonnet mistaking another author for the query's author: a CSLS hubness correction, a shrunk Rocchio weight when few positives are confirmed, a little Style-Embedding fused into LUAR, and five rounds of 10 verdicts instead of two of 25.
- **Run 3, all 512 queries, paired:** robust - frozen loop **+.047**, 95% CI [+.029, +.068] resampling the 55 query authors (better for 40 authors, worse for 13); robust - cascade +.227 [+.195, +.258]; frozen loop - cascade +.179 [+.151, +.208].
- **Validity checks** ([results/run3_robust_FROZEN.md](results/run3_robust_FROZEN.md), [results/artifact_audit.md](results/artifact_audit.md)): no label leakage (with an uninformative verifier every arm falls to .02-.11) and no real data in selection. Robust - loop holds with filler removed (+.050 [+.032, +.070]), so it is authorship. The loop's gain over the cascade is partly separating filler from the 513 query and gold snippets: a cascade given perfect filler removal would score .53-.58, so the real-data cascade-to-loop gain overstates the authorship effect.
- **Run 2's .607 was its first 144 queries,** which are easier than average; on all 512 the frozen loop scores .562. On those same 144, robust Rocchio scores .657.
- **The comparison with run 1 (.360) is unpaired** until the per-query listwise results are copied over (next steps).
- The paper's oracle GPT-5.2 tournament scores .515; OBLIQ-IR, the best published system, .211.

## What we've learned

1. **The representation matters most, and LUAR-MUD is the best one we have.** A frozen authorship encoder (the teacher OBLIQ-IR distills from) matches OBLIQ-IR's full system on its own (.207 vs .211). Style-Embedding (.076), BM25 and generic dense embeddings are far behind.
2. **LLM style descriptions hurt.** Haiku-written style descriptions score .015 alone on the synthetic set, and fusing them with LUAR lowers it from .271 to .131 (RRF) or .264 (light z-score sum). This was pre-registered in [results/PREDICTION_writing.md](results/PREDICTION_writing.md).
3. **The verifier must be told the actual criterion.** "Same author, judge style, ignore topic" beat a generic relevance prompt on 80 of 87 decided synthetic queries (+.073 [+.054, +.094]).
4. **Verifier feedback reaches past the first stage's top 50.** On real queries the loop found 55% of gold within 50 judgments, against 31% for the cascade. It works because LUAR places an author's other posts near the ones Sonnet confirms.
5. **A learned per-query classifier adds nothing at this budget.** Logistic regression and Thompson sampling matched Rocchio in simulation but never beat it. With 4–6 confirmed positives per query, they reduce to roughly the same update.
6. **The synthetic set understates the real gain:** +.068 on synthetic eval, +.199 on real queries. The simulation also overestimates the loop slightly, because Sonnet's false alarms rise on candidates that resemble its earlier finds.

## Evaluation protocol

- **Tune only on synthetic data.** The synthetic sets are built from the Blog Authorship Corpus by [src/synth_writing.py](src/synth_writing.py). `writing_synth2` (`--v2`) mirrors the real construction: each author's 10 posts are chosen to share little topic, and recurring names are scrubbed. Its 200 queries are split once (seed 0) into 100 tune and 100 eval.
- **Real queries are test-only.** Scripts refuse real queries without `--final`. Each real run uses a configuration frozen beforehand. Real Writing-Style has been scored by two frozen configurations so far: the listwise rerank (run 1) and the feedback loop with its cascade baseline (run 2, [results/qac_live_writing_FROZEN.md](results/qac_live_writing_FROZEN.md)).
- **Data already used:** the synthetic eval split and the first 144 real queries have scored the run-2 configuration. A changed method needs fresh tuning on synthetic tune data and its own frozen test. Report the number of real-query scorings when presenting results.
- **Statistics:** paired bootstrap over queries, 10,000 resamples, 95% CIs.

## Next steps

1. **Finish the real holdout.** Run the remaining 368 queries with the frozen run-2 config. That costs about $51 for both setups or about $32 for the loop alone. The run resumes from its checkpoints: `python src/pipeline.py loop final --final --max-usd <cap>`. The OpenRouter credit is spent; with an Anthropic API key, add `--backend anthropic` (same model, prompt and effort), and note the switch in [results/qac_live_writing_FROZEN.md](results/qac_live_writing_FROZEN.md) before running.
2. **Pair the headline comparison.** Copy the listwise run's per-query results from the GPU machine (`writing_big/writing/rerank_aligned_k50_sonnet.jsonl`). This is free.
3. **Untested ideas** (tune on synthetic first, then freeze):
   - frontier-written example documents as extra positives before the first round;
   - live budgets other than 50;
   - one combined system: the loop for retrieval, then a listwise rerank of what it found;
   - lowering latency, since the loop makes 2 Sonnet calls in sequence instead of 1.

## Repository layout

| Path | Contents |
|---|---|
| [src/pipeline.py](src/pipeline.py) | **Entry point.** One command per step (below), plus `status` and `test` |
| [src/get_data.sh](src/get_data.sh) | Downloads real Writing-Style into `data/writing/` |
| [src/synth_writing.py](src/synth_writing.py) | Builds the synthetic sets `data/writing_synth/` and `data/writing_synth2/` (`--v2`) |
| [src/common.py](src/common.py) | Paths, data loading, per-query gold and metrics. `OBLIQ_TASK` picks `data/<task>/` (default `writing`) |
| [src/score.py](src/score.py) | Reciprocal-rank fusion and run helpers |
| [src/embed.py](src/embed.py) | LUAR-MUD (revision-pinned) and Style-Embedding on CUDA, MPS or CPU: embeddings and score matrices |
| [src/baselines.py](src/baselines.py) | BM25 and Qwen3-Embedding-0.6B baselines |
| [src/writing_big.py](src/writing_big.py) | Run 1: listwise Sonnet rerank (Message Batches API), style-description and prompt ablations, eval |
| [src/verifier.py](src/verifier.py) | The live yes/no Sonnet verifier: prompt, verdict cache, budget cap, retries; OpenRouter or Anthropic API |
| [src/qac_sim.py](src/qac_sim.py) | Feedback-loop update rules, simulated verifier, tune/eval protocol, bootstrap |
| [src/qac_live.py](src/qac_live.py) | Run 2: pilot, selection, synthetic eval, checkpointed real-query run |
| [tests/test_pipeline.py](tests/test_pipeline.py) | Unit tests, plus regression tests that replay both live runs from the cached verdicts |
| [requirements.txt](requirements.txt) | Pinned dependencies |
| `synthetic/writing_synth*/` | Queries and qrels of the synthetic sets (the corpus is regenerated) |
| `results/` | Result tables, frozen configs and run logs for Writing-Style |
| `docs/` | [Verifier feedback write-up](docs/verifier_feedback.md) and its figures |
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

# run 2: verifier feedback loop (OPENROUTER_API_KEY, or --backend anthropic for the live steps)
python src/pipeline.py sim                                # simulated verifier, tune/eval protocol
python src/pipeline.py loop pilot --n 20 --max-usd 3      # live verifier on tune: error rates and cost
python src/pipeline.py loop select                        # pick and freeze the config (refuses once eval has run)
python src/pipeline.py loop run --max-usd 16              # synthetic eval split, once
python src/pipeline.py loop final --final --max-usd <cap> # real queries; resumes from checkpoints
python src/pipeline.py loop final --final --report-only   # rescore the real checkpoints, no API calls

python src/pipeline.py test                    # 18 tests; the regression ones replay both live runs offline
```

The laptop environment above (Apple MPS) reproduces every feedback-loop result; LUAR-MUD embeddings come out bit-identical. Run 1 and the dense baseline were run on the GPU machine (`.venv`: torch 2.14.1+cu126, sentence-transformers 6.2.0, anthropic 2.3.0), whose per-query rerank outputs are not in this repo.

## Caveats

- **Run 2 covers 144 of 512 real queries.** The full-set number could differ.
- **The two frozen systems use different verifier formats:** run 1 ranks the top 50 in one listwise call; run 2 asks for yes/no verdicts in rounds of 25.
- **Every result is a single run,** so there is no estimate of run-to-run variance from LLM sampling.
- **The gains need a frontier model at query time.** Without one, LUAR alone (.207) is level with OBLIQ-IR (.211).
