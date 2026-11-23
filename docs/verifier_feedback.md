# Verifier-Guided Relevance Feedback for Oblique Retrieval

2026-11-18 · @Hamza Maksumic

## Summary

Letting the verifier steer retrieval beats today's cascade at the same budget. Between two rounds of 25 judged documents, the query vector moves toward the documents Sonnet confirms and away from those it rejects: Rocchio relevance feedback. Today's cascade instead has the verifier judge the first stage's top 50. Both get the same verifier and 50 judgments per query, and the gain holds on the synthetic set and on the real Writing-Style holdout.

| Writing-Style, 50 judged docs per query | Today's cascade | Feedback loop | Difference [95% CI] |
| --- | --- | --- | --- |
| Synthetic eval split (100 queries), live Sonnet verifier | 0.410 | 0.479 | +0.068 [+0.037, +0.101] |
| Real holdout (first 144 of 512 queries), live Sonnet verifier | 0.408 | 0.607 | +0.199 [+0.162, +0.238] |

All numbers are nDCG@10. The repo's frozen real system (LUAR + Sonnet listwise rerank of the top 50) scored 0.360 on all 512 queries. That comparison is unpaired.

- **Twitter (simulation only):** the loop helps a little with a perfect verifier and not at all with a noisy one. The topical embedding does not encode implicit stance, so feedback has little to work with.
- **A learned classifier added nothing:** per-query logistic regression and Thompson sampling matched Rocchio but never beat it, so every live run uses Rocchio.
- **Coverage:** the real run stopped at 144 of 512 queries, when the course's OpenRouter credit ran out.

## The idea: let the verifier steer retrieval

OBLIQ-Bench's queries hinge on a hidden attribute, such as the same author or the same implicit stance. An LLM verifier can often recognize a relevant document when shown one, but a retriever cannot find it. The idea is to turn the verifier's judgments into a better query vector while the query is being answered.

A dense retriever scores every document as w · φ(d), with w fixed to the query embedding e(q). Here w is updated after each round of verdicts:

```math
w = e(q) + \beta \cdot \operatorname{mean}_{d \in \text{yes}} \phi(d) - \gamma \cdot \operatorname{mean}_{d \in \text{no}} \phi(d)
```

The corpus is still scored with one dot product per document, so the update is cheap; the verifier's judgments are the only expensive step. This is Rocchio relevance feedback (1971), with an LLM in place of the human judge.

The project began from a more general framing: treat each query as a classifier, learned per query from the query, the verdicts and unlabeled documents. That classifier matched Rocchio but never beat it. With 4–6 confirmed positives per query, it reduces to roughly the same update (see Interpretation).

Learning from the system's own verdicts at query time is inference, not leakage. Nothing is learned from benchmark gold, and real queries are scored only by frozen configurations.

## Methods

Every method spends the same verifier budget, in rounds of 25 documents. Between rounds it may update its scores. The final ranking puts verified-yes documents first, then unjudged documents by the method's last score, then verified-no documents.

![The feedback loop: first stage, pick 25 unjudged, Sonnet verifier, update w, rescore, repeat until the budget is spent](img/qac_loop.png)

*The feedback loop, with the Rocchio update used in every live run.*

**Representations**

- **Writing-Style:** LUAR-MUD, the authorship encoder the repo already uses as its first stage. Each snippet is one episode of up to 512 tokens, L2-normalized. Run on Apple MPS, it reproduces the repo's first stage exactly: 0.271 / 0.444 synthetic and 0.207 / 0.376 real (nDCG@10 / R@100).
- **Twitter:** Qwen3-Embedding-0.6B on the tweet text alone, without the repo's glosses or HyDE. Its synthetic first stage (0.073 / 0.276) is weaker than the repo's Twitter first stage.
- **Whitening:** optional, with shrinkage α (α = 1 is centering only), chosen on the tune split.

**Update rules.** Rocchio is the rule carried into the live runs. The alternatives were tested in simulation only, to check whether a learned rule does better.

| Rule | Score after each round | Used live |
| --- | --- | --- |
| Cascade (today) | First-stage score, unchanged: it judges the top 25, 50, … in rank order | Yes, as the baseline |
| Rocchio | Query vector + β · mean(verified yes) − γ · mean(verified no) | Yes |
| Nearest | z(first-stage score) + η · z(max cosine to the query or to any verified yes) | No |
| Logistic | Per-query logistic regression. Positives: verified yes plus the query; negatives: verified no plus 1,000 random documents. Weights pulled toward the first stage with strength λ | No |
| Thompson | Logistic, but each round takes the top unjudged document under each of 25 posterior samples | No |

**Verifiers**

- **Simulated:** answers from gold. Errors are drawn once per (query, document): a gold document is missed with probability fn, any other is accepted with probability fp. Every method sees the same draws.
- **Live:** Sonnet 5.5 through OpenRouter, medium effort, JSON-schema output. Each call judges up to 25 candidates ("same author as the query: yes or no"), shuffled, with texts cut at 3,000 characters.
- **Live prompt:** it keeps the repo's aligned Writing-Style criteria (judge style, ignore topic) and changes only the task, from ranking to yes/no. Within a query each document is judged once, and every method that asks gets that verdict.

**Leakage protocol**

- **Synthetic only during development.** Gold is read by the simulated verifier, which refuses any non-synthetic task, and by scoring afterwards. The methods see document text and verdicts only.
- **One split.** Synthetic queries are split once (seed 0) into tune and eval halves. Settings are chosen on tune; eval is run once.
- **One frozen real run.** Its plan is recorded before it starts, in `results/qac_live_writing_FROZEN.md`. The script refuses real queries without `--final`.

## Data: how the synthetic sets were built

Both synthetic sets are the repo's existing tuning sets, built by `src/synth_writing.py --v2` and `archive/src/synth_twitter.py --v2`. We regenerated Writing-Style and checked it was byte-identical to the committed copy. For Twitter we used the committed files over the real tweet corpus.

| Set | Documents | Queries used | Gold per query | Gold rule |
| --- | --- | --- | --- | --- |
| Writing-Style synthetic (`writing_synth2`) | 10,000 blog posts | 200 | 9 | The query author's other 9 posts |
| Twitter synthetic (`twitter_synth2`) | 72,122 real tweets | 175 of 205 | 8.2 | Seed + Sonnet grade 2, implicit only |
| Writing-Style real (holdout) | 10,389 | 512 (144 run) | 9 | Benchmark gold |

**Writing-Style synthetic**

- **Source:** the Blog Authorship Corpus (`tasksource/blog_authorship_corpus`), so no real benchmark document is used.
- **Filtering:** posts of 1,500–3,700 characters, mostly ASCII, deduplicated. Only authors with at least 20 such posts are eligible.
- **Authors:** 1,000 sampled (seed 0). Each author's 10 posts are chosen by greedy farthest-point selection on TF-IDF cosine, so they share little topic.
- **Scrubbing:** capitalized mid-sentence words that recur across an author's posts (names, places, pets) become `[NAME]`.
- **Queries:** 200 authors are sampled. The query is one of their posts, excluded from its own results; gold is the other 9. This mirrors the real task's construction.

**Twitter synthetic**

- **Corpus:** the benchmark's 72,122 tweets. Only documents are reused; the real 281 queries and their labels are never touched.
- **Queries:** Sonnet reads a random seed tweet. If it takes a clear stance, Sonnet writes a 25–50-word request for the general stance ("Find tweets where users are implicitly …"), with names paraphrased.
- **Why v2:** v1's requests kept seed-specific details, and plain dense search scored about 0.29 nDCG@10 on them, against about 0.01 on the real queries.
- **Pool:** per query, the top 30 from dense retrieval on the request, the seed's 30 nearest neighbours, and BM25 on the seed.
- **Gold:** the seed plus pooled tweets that Sonnet grades 2 ("clearly takes the described stance"). A top-up round also judged tweets the repo's systems ranked in their top 10 but the pool had missed.
- **Implicit only:** Opus labels each positive implicit or explicit, and only implicit positives are kept (`qrels_impl.tsv`), matching how the paper built its gold.
- **Known bias:** 38% of eval gold lies in the seed's 30 nearest neighbours plus the seed: 31 of 72,122 tweets per query.

**Split.** Queries with gold are sorted by id, permuted with seed 0 and halved: Writing-Style 100 tune / 100 eval, Twitter 87 tune / 88 eval.

## Simulation results

With a perfect simulated verifier and 100 judged documents, Rocchio feedback lifts Writing-Style nDCG@10 from 0.524 to 0.695 (+0.171). On Twitter it moves only from 0.363 to 0.398, and any verifier noise erases that.

![nDCG@10 by verifier budget for today's cascade and the Rocchio loop, Writing-Style and Twitter](img/qac_sim_budget.png)

*Source: `results/qac_sim_writing_synth2.txt`, `archive/results/qac_sim_twitter_synth2.txt`, eval split: 100 Writing-Style and 88 Twitter queries.*

On Writing-Style the loop with 50 judged documents (0.618) already beats the cascade with 100 (0.524).

**Rocchio's gain over today's cascade at 100 judged documents** (eval split, nDCG@10, 95% paired-bootstrap CI, 10,000 resamples; both methods see the same noise draws):

| Task | Perfect verifier | Misses 20%, false alarms 1% | Misses 40%, false alarms 3% |
| --- | --- | --- | --- |
| Writing-Style: Rocchio gain | +0.171 [+0.131, +0.212] | +0.120 [+0.084, +0.158] | +0.060 [+0.026, +0.094] |
| Writing-Style: today's cascade, nDCG@10 | 0.524 | 0.434 | 0.342 |
| Twitter: Rocchio gain | +0.034 [−0.000, +0.070] | +0.000 [−0.035, +0.035] | +0.008 [−0.020, +0.036] |
| Twitter: today's cascade, nDCG@10 | 0.363 | 0.285 | 0.192 |

**Learned rules did not beat Rocchio.** With a perfect verifier, per-query logistic regression gained +0.165 on Writing-Style and +0.038 on Twitter, and Thompson sampling +0.168 and +0.024. The nearest-neighbour rule was weaker (+0.094, +0.021). Under noise neither learned rule did better. On Twitter at 40% misses and 3% false alarms both fell below the cascade (logistic −0.023, Thompson −0.038, the latter significant).

- **Ceiling with oracle positives:** half of each query's gold is given as positives and the other half retrieved. Writing-Style rises from 0.246 (first stage) to 0.439 with Rocchio. Twitter rises from 0.055 to 0.119 with Rocchio, and to 0.156 with logistic, the one place a learned rule helped. LUAR's space supports feedback on authorship; Qwen3-Embedding supports much less on implicit stance.
- **Whitening with no labels:** it barely moves Writing-Style (eval 0.257 to 0.265) and hurts Twitter (tune 0.077 to 0.065 or lower), so Twitter keeps raw vectors.
- **Twitter pooling bias:** today's cascade finds 185 eval gold, Rocchio 218. Of the 33 extra, 14 lie in the seed's 31-tweet neighbourhood, which the gold pool over-samples.
- **Settings chosen on tune:** Rocchio α = 1 (centering), β = 2, γ = 1 on Writing-Style; raw vectors, β = 1, γ = 0.5 on Twitter.

## Live verifier on the synthetic set

With real Sonnet doing the judging, the loop still beats the cascade on the 100 synthetic eval queries: 0.479 vs 0.410 nDCG@10 at 50 judged documents, +0.068 [+0.037, +0.101].

1. **Pilot (tune split, 20 queries, cascade only, 1,000 judgments).** Sonnet missed 10.5% of gold (8 of 76) and accepted 4.2% of other authors' posts (39 of 924), for a precision of 63.6%. It cost $0.086 per query for 50 judged documents and used no thinking tokens.
2. **Selection.** Simulation on the tune split at those error rates, budget 50, over Rocchio and the two alternatives (nearest, logistic). Rocchio won (α = 1, β = 2, γ = 1; simulated tune 0.514 vs 0.428 for the cascade). It was frozen in `results/qac_live_writing_FROZEN.md` before the eval run.
3. **Eval run, once:** both methods on the 100 eval queries.

| 100 eval queries, 50 judged docs | nDCG@10 | Gold found | R@100 |
| --- | --- | --- | --- |
| LUAR first stage, no verifier | 0.257 | — | 0.420 |
| Today's cascade | 0.410 | 36.0% | 0.426 |
| Feedback loop (Rocchio) | 0.479 | 45.6% | 0.516 |

- **Difference:** +0.068 [+0.037, +0.101]; the loop was better on 43 queries and worse on 25. After the first 25 judged documents the methods stand at 0.426 vs 0.372.
- **Verifier on eval:** misses 8.6% of gold among the cascade's candidates and 9.0% among the loop's. False alarms rise from 4.1% to 5.9%, and precision is 60.8% vs 58.0%.
- **Against the simulation:** at the tune-measured error rates it predicted +0.091 [+0.058, +0.125]. It got the cascade exactly (0.410) but overestimated the loop (0.501 vs 0.479).
- **Why it overestimated:** simulated errors are uniform. Sonnet's false alarms rise on the loop's candidates, which resemble its earlier finds, wrong ones included.
- **Context, unpaired:** the repo's listwise Sonnet rerank of the top 50 scored 0.410 on all 200 synthetic queries, not on this split.

## Holdout test on the real Writing-Style queries

On the first 144 of the 512 real queries, the frozen feedback loop scores 0.607 nDCG@10 against 0.408 for the cascade: +0.199 [+0.162, +0.238], better on 100 queries and worse on 19.

**Protocol**

- **Data:** OBLIQ-Bench `analogues/writing`: 10,389 documents, 512 queries, 4-19 gold each (9 on average; corrected 2026-11-22). LUAR embeddings computed on MPS reproduce the repo's published first stage (0.207 / 0.376).
- **Recorded before any real query was judged:** the frozen config, unchanged, and a fixed query order (a seed-0 permutation of the sorted ids), run 8 at a time. A query counts only if both methods finish it. The run stops when the credit runs out, and the primary analysis is the paired loop − cascade difference.
- **Checkpoints:** each finished query is written to disk at once, and a batch of queries starts only if the remaining budget can finish it.
- **Stopping:** the run stopped at 141 queries on the $19.85 cap. At the user's request it resumed with the cap raised to the key's full credit, and stopped at 144 ($20.13 spent).

| First 144 real queries, 50 judged docs | nDCG@10 | Gold found | R@100 |
| --- | --- | --- | --- |
| LUAR first stage, no verifier | 0.211 | — | 0.397 |
| Today's cascade | 0.408 | 31.2% | 0.422 |
| Feedback loop (frozen Rocchio) | 0.607 | 55.3% | 0.645 |

- **Representative sample:** the 144 are exactly the first 144 of the fixed order. LUAR alone scores 0.211 on them and 0.207 on all 512.
- **Stable estimate:** the paired gain stayed between +0.152 and +0.203 at every checkpoint. Its CI excluded zero from the first checkpoint (8 queries) on.
- **After 25 judged documents:** 0.527 vs 0.357.
- **Verifier:** misses 6.2% of gold among the cascade's candidates and 10.1% among the loop's. False alarms are 3.0% and 4.7%, precision 64.3% and 67.4%. Sonnet erred less often than on synthetic.
- **Integrity checks, all passed on the 144:** the completed set equals the order prefix, and each method judged 50 unique, non-excluded documents per query. Every verdict in the records is Sonnet's cached answer, and no document was judged twice. The cascade judged exactly LUAR's top 50, and nDCG recomputed from the saved rankings matches.

![nDCG@10 on the real Writing-Style queries: the loop against reported baselines](img/qac_real_context.png)

*Sources: `results/final_big_writing.txt` (repo and paper numbers, all 512 queries); `results/qac_live_writing_final.txt` (loop, first 144).*

The repo's frozen system is the fairest of these comparisons: same model, about the same cost, but scored on all 512 queries, so the 0.360 vs 0.607 gap is unpaired.

## Interpretation and caveats

Verifier feedback works when the representation already encodes the hidden attribute. LUAR encodes authorship, so an author's other posts sit near the ones the verifier confirms. Qwen3-Embedding encodes topic, not implicit stance, so on Twitter there is little for feedback to move toward.

**What the results show**

- **Feedback reaches past the first stage's top 50.** On real queries the loop found 55% of gold within 50 judgments, against 31%, and R@100 rose from 0.42 to 0.65.
- **The synthetic set understated the real effect:** +0.068 there, +0.199 on real queries. One untested explanation is that the real authors' styles are more distinctive than the synthetic blog posts, so LUAR clusters them better. Sonnet also erred less on real data.
- **A learned classifier adds nothing at this budget.** After 50 judgments a query has 4–6 confirmed positives, against 512 weights to set in LUAR's space. Tuning pushed logistic regression to the strongest regularization on offer (λ = 100), where its update is roughly a reweighted Rocchio. On Writing-Style its picks after round 1 overlapped Rocchio's by 53%, against 25% for the cascade, and it found the same share of gold (62% vs 61%).

**Caveats**

- **Coverage:** 144 of 512 real queries. They are a random prefix, but the full-set number could differ.
- **Unpaired headline comparison:** the repo's frozen listwise system (0.360) was scored on all 512. Its per-query results are on the GPU machine and would make the comparison paired.
- **Different baseline format:** our cascade uses yes/no verdicts, while the repo's frozen system ranks the top 50 in one listwise call. On synthetic data both score 0.410, on different query sets.
- **Latency:** the loop makes 2 Sonnet calls in sequence instead of 1.
- **One task tested live:** Twitter was only simulated, with a weaker first stage than the repo's. Math's synthetic set has 1 gold per query, so feedback has nothing to generalize from; Congress was not tried.
- **Untested:** frontier-written example documents as extra positives (the "teach call"), an LLM hidden-state representation for Twitter, and live budgets other than 50.
- **Data now used:** the synthetic eval split and the first 144 real queries have scored this configuration. A changed method must be tuned on synthetic data again before its own frozen test.

## Cost

The live work cost $34.87 of the $35 OpenRouter credit, at Sonnet 5.5's $2 / $10 per million input / output tokens. Simulation is free.

| Stage | Queries | Sonnet calls | Input tokens | Spend |
| --- | --- | --- | --- | --- |
| Pilot (tune split, cascade only) | 20 | 40 | 0.79 M | $1.72 |
| Synthetic eval (both methods) | 100 | 392 | 6.00 M | $13.02 |
| Real holdout (both methods) | 144 | 575 | 9.25 M | $20.13 |
| Key check and format probes | — | 2 | — | $0.001 |

- **Per query:** one method alone costs about $0.086 for 50 judged documents, against $0.077 for the repo's single listwise call. Running both methods costs $0.140, because overlapping documents are judged once.
- **Where it goes:** input tokens, about 20,000 per call of 25 posts. Output is about 300 tokens per call, with no thinking.
- **To finish the holdout:** the remaining 368 queries need about $51 for both methods, or about $32 for the loop alone.

## Next steps

Finishing the real holdout comes first: it turns the headline into a full-benchmark number.

1. **Finish the 368 remaining real queries** with the same frozen config (about $51 for both methods). The run resumes from its checkpoints.
2. **Make the headline comparison paired** by copying the repo's per-query listwise results from the GPU machine (`writing_big/writing/rerank_aligned_k50_sonnet.jsonl`). This costs nothing.
3. **Test the representation hypothesis on Twitter** with Qwen3-8B hidden states on the GPU machine. Simulate first, as for Writing-Style.
4. **Try frontier-written examples:** a frontier model writes example documents as extra positives before the first round, which may help descriptive tasks most. With many more labels per query, a learned rule may also become worth revisiting. Tune on synthetic data, then freeze.

## Reproducing

The Writing-Style parts run on a laptop (Apple MPS) in the `.venv-qac` environment ([requirements.txt](../requirements.txt)), through `src/pipeline.py`. The `qac` prefix stands for query-as-classifier, the framing the project started from. `python src/pipeline.py test` replays both live runs from the cached verdicts and checks that every saved ranking and the numbers above come back.

| File | What it holds |
| --- | --- |
| `src/embed.py` | LUAR-MUD embeddings (revision-pinned), written to `runs/<task>/` |
| `src/qac_sim.py` | Rocchio and the alternative update rules, the simulated verifier, the tune/eval protocol and the bootstrap |
| `src/verifier.py` | The live Sonnet verifier: prompt, cache, budget cap, retries; OpenRouter or Anthropic API backend |
| `src/qac_live.py` | Pilot, selection, synthetic eval, and the checkpointed real-query run |
| `results/qac_sim_writing_synth2.txt` | Simulation output |
| `results/qac_live_writing_synth2.txt` | Pilot, selection and synthetic eval log |
| `results/qac_live_writing_FROZEN.md` | The frozen config and both run plans, recorded before each run, with outcomes appended |
| `results/qac_live_writing_final.txt` | The real-query run log |
| `runs/writing_synth2/`, `runs/writing/` (gitignored) | Embeddings, Sonnet verdict caches, per-query results |
| `archive/src/qac_poolbias.py`, `archive/results/qac_sim_twitter_synth2.txt` | The Twitter simulation and pooling-bias check |

```bash
python src/pipeline.py data                  # real Writing-Style + synthetic set (synth_writing.py --v2)
python src/pipeline.py embed                 # LUAR-MUD, synthetic set
python src/pipeline.py sim                   # simulation -> results/qac_sim_writing_synth2.txt

# live verifier (OPENROUTER_API_KEY)
python src/pipeline.py loop pilot --n 20 --max-usd 3
python src/pipeline.py loop select
python src/pipeline.py loop run --max-usd 16
python src/pipeline.py embed --real
python src/pipeline.py loop final --final --max-usd <cap>   # resumes from checkpoints
```

The Twitter rows were produced before the repo was refocused on Writing-Style. To rerun them, check out commit `58e902a` and run, from `src/`: `OBLIQ_TASK=twitter_synth2 python qac_embed.py qwen`, then `python qac_sim.py --rep qwen3 --qrels qrels_impl.tsv` and `python qac_poolbias.py --qrels qrels_impl.tsv` with the same task (data via `get_data.sh` and `link_synthetic.sh`).
