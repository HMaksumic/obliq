# obliq-retrieval: Writing-Style

This repo works on the **Writing-Style** task of [OBLIQ-Bench](https://huggingface.co/datasets/dianetc/OBLIQ-Bench) (`analogues/writing`). Given one snippet, the task is to find the other snippets by the same author, whatever their topic. The corpus has 10,389 snippets and 512 queries, with 9 gold snippets per query. Relevance depends on an attribute the text never states (authorship), so topical retrieval fails.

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
| LUAR + yes/no Sonnet verdicts on the top 50 ("cascade", paired baseline) | first 144 | .408 | .422 | 0.086 |
| **LUAR + verifier feedback loop, 50 verdicts (frozen run 2)** | **first 144** | **.607** | **.645** | 0.086 |

- **Current best: the verifier feedback loop,** written up in [docs/verifier_feedback.md](docs/verifier_feedback.md). Sonnet judges 25 candidates, the query vector moves toward the confirmed ones (Rocchio), and it judges 25 more. Against the cascade with the same verifier and budget, the loop gains **+.199 [+.162, +.238]** (paired, better on 100 queries, worse on 19).
- **The run is incomplete:** it stopped at 144 of 512 queries when the API credit ran out. The 144 are a fixed random prefix: LUAR alone scores .211 on them and .207 on all 512.
- **The comparison with run 1 (.360) is unpaired** until the per-query listwise results are copied over (next steps, item 2).
- The paper's oracle GPT-5.2 tournament scores .515.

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

1. **Finish the real holdout.** Run the remaining 368 queries with the frozen run-2 config. That costs about $51 for both setups or about $32 for the loop alone. The run resumes from its checkpoints: `OBLIQ_TASK=writing python qac_live.py final --final --max-usd <cap>`.
2. **Pair the headline comparison.** Copy the listwise run's per-query results from the GPU machine (`writing_big/writing/rerank_aligned_k50_sonnet.jsonl`). This is free.
3. **Untested ideas** (tune on synthetic first, then freeze):
   - frontier-written example documents as extra positives before the first round;
   - live budgets other than 50;
   - one combined system: the loop for retrieval, then a listwise rerank of what it found;
   - lowering latency, since the loop makes 2 Sonnet calls in sequence instead of 1.

## Repository layout

| Path | Contents |
|---|---|
| [src/get_data.sh](src/get_data.sh) | Downloads real Writing-Style into `data/writing/` |
| [src/synth_writing.py](src/synth_writing.py) | Builds the synthetic sets `data/writing_synth/` and `data/writing_synth2/` (`--v2`) |
| [src/common.py](src/common.py) | Data loading and metrics. `OBLIQ_TASK` picks `data/<task>/` (default `writing`) |
| [src/score.py](src/score.py) | Reciprocal-rank fusion and run helpers |
| [src/baselines.py](src/baselines.py) | BM25 and Qwen3-Embedding-0.6B baselines |
| [src/style_enc.py](src/style_enc.py) | LUAR-MUD and Style-Embedding retrievers (GPU) |
| [src/writing_big.py](src/writing_big.py) | Run 1: style descriptions, aligned/generic listwise Sonnet rerank, eval (Anthropic API) |
| [src/qac_embed.py](src/qac_embed.py) | LUAR-MUD (and Qwen3) embeddings on MPS or CUDA, for the loop |
| [src/qac_sim.py](src/qac_sim.py) | Feedback-loop update rules, simulated verifier, tune/eval protocol, bootstrap |
| [src/qac_live.py](src/qac_live.py) | Run 2: live Sonnet verifier (OpenRouter), pilot, selection, synthetic eval, checkpointed real run |
| `synthetic/writing_synth*/` | Queries and qrels of the synthetic sets (the corpus is regenerated) |
| `results/` | Result tables, frozen configs and run logs for Writing-Style |
| `docs/` | [Verifier feedback write-up](docs/verifier_feedback.md) and its figures |
| `archive/` | Math, Twitter-Conflict and Congress work, plus cross-task diagnostics (see [archive/README.md](archive/README.md)) |

Not committed (`.gitignore`): `data/`, `runs/` (embeddings, Sonnet verdict caches, per-query results) and the listwise reranker outputs in `writing_big/`.

## Reproducing

Two environments:
- **`.venv-qac`:** laptop with Apple MPS. torch 2.8.0, transformers 4.57.6, sentence-transformers 5.2.0. Used for the feedback loop.
- **`.venv`:** GPU machine. torch 2.14.1+cu126, sentence-transformers 6.2.0, bm25s 0.3.15, anthropic 2.3.0. Used for baselines, `style_enc.py` and run 1.

Run everything from `src/`.

```bash
# data
./get_data.sh                          # real task -> data/writing/
python synth_writing.py --v2           # synthetic -> data/writing_synth2/ (byte-identical to the committed qrels)

# baselines and first stage
OBLIQ_TASK=writing python baselines.py
OBLIQ_TASK=writing_synth2 python style_enc.py

# run 1: listwise aligned rerank (ANTHROPIC_API_KEY); see the writing_big.py docstring
OBLIQ_TASK=writing_synth2 python writing_big.py rerank-submit --variant aligned
OBLIQ_TASK=writing_synth2 python writing_big.py rerank-collect --variant aligned
OBLIQ_TASK=writing_synth2 python writing_big.py eval

# run 2: verifier feedback loop (OPENROUTER_API_KEY for the live steps)
OBLIQ_TASK=writing_synth2 python qac_embed.py luar
OBLIQ_TASK=writing_synth2 python qac_sim.py --rep luar --query-is-doc
OBLIQ_TASK=writing_synth2 python qac_live.py pilot --n 20 --max-usd 3
OBLIQ_TASK=writing_synth2 python qac_live.py select
OBLIQ_TASK=writing_synth2 python qac_live.py run --max-usd 16
OBLIQ_TASK=writing python qac_embed.py luar
OBLIQ_TASK=writing python qac_live.py final --final --max-usd <cap>   # resumes from checkpoints
```

## Caveats

- **Run 2 covers 144 of 512 real queries.** The full-set number could differ.
- **The two frozen systems use different verifier formats:** run 1 ranks the top 50 in one listwise call; run 2 asks for yes/no verdicts in rounds of 25.
- **Every result is a single run,** so there is no estimate of run-to-run variance from LLM sampling.
- **The gains need a frontier model at query time.** Without one, LUAR alone (.207) is level with OBLIQ-IR (.211).
