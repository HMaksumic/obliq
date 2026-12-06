# How much does the judge matter? Judges of different sizes, and a final rerank (parts E and D)

Alain Irakarama, 2026-12-07. OBLIQ Writing-Style. Every choice and all training used **synthetic queries only**. The **512 real queries** were then run once, with settings frozen beforehand ([results/judges_real_FROZEN.md](../results/judges_real_FROZEN.md)).
Code: [src/judges.py](../src/judges.py), [src/judge_ladder.py](../src/judge_ladder.py), [src/judge_distill.py](../src/judge_distill.py), [src/rerank_final.py](../src/rerank_final.py), [src/judge_real.py](../src/judge_real.py). Results: `results/judges/*.json`. Slides: [judge_slides.pptx](judge_slides.pptx).

## The question

Our pipeline:
1. LUAR retrieves the top k posts.
2. A **relevance judge** (an LLM) says yes/no to each post: "same author as the query?".
3. Rocchio moves the query toward the "yes" posts and away from the "no" posts.
4. We search again.

The team's judge is Sonnet 5.5.

- **Part E:** how much does the system's score depend on how good the judge is? Can a small model trained on a larger model's answers replace it?
- **Part D:** does a final LLM rerank of the result list help?

Hamza answered part E in simulation, by adding fake errors to Sonnet's answers ([results/verifier_curve.md](../results/verifier_curve.md)). Here we answer it with **real judges**, from an 8B model to Opus 5.5.

## Setup

- **Data:** the synthetic Writing-Style set (`writing_synth2`, blog authors), the 100-query **eval** split. This is the same split as Hamza's simulation, so the numbers are directly comparable.
- **Three systems (arms)**, unchanged from the team's code, each allowed 50 judgments per query:
  - **cascade (no feedback):** LUAR's top 50 are judged, and the "yes" posts move to the top;
  - **frozen loop (k = 25):** Rocchio feedback, 2 rounds of 25;
  - **robust Rocchio (k = 10):** 5 rounds of 10, Hamza's `feedback.CANDIDATE_B`.
- **The only thing that changes is the judge.** Every judge gets the same prompt (`verifier.PROMPT`, 25 posts per call) and must answer in the same format.
- **Judges:**
  - seven models through Prime Intellect's API;
  - Qwen3-8B on Tinker, untrained and trained on Sonnet's answers. It reads one post at a time and says yes when p(yes) ≥ a threshold, picked on the 100 synthetic **tune** queries.
- **Judge error rates**, measured on LUAR's top 50:
  - **miss:** a true post by the author judged "no";
  - **false alarm:** a post by someone else judged "yes";
  - **precision:** the share of "yes" answers that were right.
- **Score:** nDCG@10, which measures how good the top 10 results are (higher is better). 95% confidence intervals come from a bootstrap over the 100 queries, paired for differences. A difference is **significant** when its interval does not include 0.

## Part E: main result

nDCG@10 on the 100 synthetic eval queries. LUAR alone, with no judge, scores **0.257**.

| Judge | Cascade | Frozen loop (k = 25) | Robust Rocchio (k = 10) | Miss | False alarm | Precision | Cost (100 queries) |
|---|---|---|---|---|---|---|---|
| Qwen3-8B, untrained | 0.088 | 0.094 | 0.108 | 85.8% | 1.8% | 34.8% | 11.2M Tinker tokens |
| Qwen3.5-9B | 0.116 | 0.135 | 0.141 | 75.0% | 6.2% | 21.8% | $0.49 |
| Llama-3.3-70B | 0.158 | 0.178 | 0.201 | 70.7% | 1.8% | 53.1% | $4.18 |
| Gemma-4-26B (4B active) | 0.243 | 0.238 | 0.280 | 36.1% | 27.7% | 13.8% | $0.56 |
| Claude Haiku 4.5 | 0.299 | 0.308 | 0.340 | 31.2% | 9.9% | 32.6% | $6.28 |
| Gemma-4-31B | 0.325 | 0.332 | 0.357 | 23.8% | 12.2% | 30.3% | $1.09 |
| **Sonnet-trained Qwen3-8B (mine)** | **0.354** | **0.407** | **0.435** | 15.7% | 7.7% | 43.1% | 10.6M Tinker tokens |
| **Claude Sonnet 5.5** (the team's judge) | **0.414** | **0.477** | **0.509** | 8.6% | 3.6% | 64.1% | $16.70 |
| **Claude Opus 5.5** | **0.443** | **0.553** | **0.572** | 2.5% | 2.7% | 71.7% | $38.00 |

95% CIs on single scores are about ±0.04 to ±0.07 (in `results/judges/<tag>_eval.json`).

### Does the feedback loop beat the cascade? (paired differences in nDCG@10)

| Judge | Robust − cascade | Frozen loop − cascade | Robust − frozen loop |
|---|---|---|---|
| Qwen3-8B, untrained | +0.020 [−0.000, +0.042] | +0.005 [−0.015, +0.028] | +0.014 [−0.003, +0.032] |
| Qwen3.5-9B | +0.025 [+0.005, +0.046] | +0.019 [+0.002, +0.039] | +0.006 [−0.013, +0.026] |
| Llama-3.3-70B | +0.043 [+0.019, +0.067] | +0.019 [−0.000, +0.041] | +0.023 [+0.003, +0.045] |
| Gemma-4-26B | +0.037 [+0.012, +0.063] | −0.005 [−0.032, +0.023] | +0.042 [+0.013, +0.071] |
| Haiku 4.5 | +0.041 [+0.015, +0.071] | +0.009 [−0.022, +0.044] | +0.032 [+0.007, +0.058] |
| Gemma-4-31B | +0.032 [+0.010, +0.058] | +0.008 [−0.020, +0.037] | +0.024 [−0.001, +0.051] |
| Sonnet-trained Qwen3-8B | +0.081 [+0.054, +0.110] | +0.054 [+0.027, +0.081] | +0.028 [+0.007, +0.049] |
| Sonnet 5.5 | +0.095 [+0.063, +0.129] | +0.063 [+0.031, +0.096] | +0.032 [+0.006, +0.062] |
| Opus 5.5 | **+0.129 [+0.092, +0.165]** | **+0.110 [+0.073, +0.146]** | +0.019 [−0.004, +0.042] |

## What we found (part E)

1. **The judge is the biggest lever in the system.** With the same retriever, loop and prompt, robust Rocchio goes from **0.11** (untrained Qwen3-8B) to **0.57** (Opus 5.5). Any change to the loop itself is small by comparison.

2. **A small model trained on Sonnet's answers comes close to Sonnet.** Sonnet labelled 20,000 (query, post) pairs on synthetic queries (see "How the Sonnet-trained Qwen was made"). Qwen3-8B trained on those labels goes from 0.108 to **0.435** on robust Rocchio. Paired on the same 100 queries:

   | Sonnet-trained Qwen3-8B vs | Robust nDCG@10 difference |
   |---|---|
   | Qwen3-8B untrained | **+0.327 [+0.262, +0.393]** |
   | Haiku 4.5 | **+0.095 [+0.058, +0.134]** |
   | Gemma-4-31B (4× bigger) | **+0.078 [+0.045, +0.114]** |
   | Sonnet 5.5 (whose answers it learned from) | −0.074 [−0.113, −0.042] |

   - **It beats Haiku and Gemma-31B, and closes about 82% of the gap between untrained Qwen and Sonnet.**
   - **The loop works with it almost as well as with Sonnet:** robust − cascade is +0.081, against Sonnet's +0.095.
   - **Its main weakness is false alarms:** it says "yes" to the wrong author twice as often as Sonnet (7.7% vs 3.6%).
   - **It needs no API calls at search time,** and an 8B model could run locally.

3. **A weak judge is worse than no judge.** Untrained Qwen3-8B, Qwen3.5-9B and Llama-70B score *below* LUAR alone (0.257) in every arm. Gemma-26B is below it except with robust Rocchio (0.280). Their "yes" answers are mostly wrong, and the system puts those posts at the top.

4. **The better the judge, the more the feedback loop pays off.** Robust − cascade grows from about +0.02 with the weakest judges, to +0.04 with Haiku and the Gemmas, +0.08 with the Sonnet-trained Qwen, +0.10 with Sonnet and +0.13 with Opus. The loop turns good yes/no answers into more found posts; it can't fix bad ones.

5. **Robust Rocchio's changes matter most for mid-level judges, and least for Opus.** Robust − frozen loop is significant for Gemma-26B, Haiku, Llama, the Sonnet-trained Qwen and Sonnet (+0.02 to +0.04). It is not significant for Opus (+0.019) or the weakest judges. This matches Hamza's simulation: robust Rocchio guards against false alarms, so it helps less when the judge rarely makes them.

6. **Hamza's simulated curve holds up against real judges.** Reading his curve at each judge's measured error rates:

   | Judge | Measured miss / false alarm | Nearest point on his curve | Predicted (cascade / loop / robust) | Measured |
   |---|---|---|---|---|
   | Opus 5.5 | 2.5% / 2.7% | x ≈ 0.25–0.5 | ≈ 0.45 / 0.57 / 0.60 | 0.443 / 0.553 / 0.572 |
   | Sonnet 5.5 | 8.6% / 3.6% | x = 1 | 0.408 / 0.500 / 0.534 | 0.414 / 0.477 / 0.509 |
   | Gemma-4-31B | 23.8% / 12.2% | x ≈ 2–3 | 0.30–0.35 / 0.31–0.40 / 0.36–0.44 | 0.325 / 0.332 / 0.357 |
   | Haiku 4.5 | 31.2% / 9.9% | x ≈ 3 | 0.304 / 0.313 / 0.355 | 0.299 / 0.308 / 0.340 |

   - **For judges that make Sonnet-like errors, the curve predicts the real scores to within about 0.03.**
   - **It doesn't fit the weak judges** (Qwen-9B, Llama-70B, untrained Qwen-8B), because their errors are of a different kind.
     - They say "no" to almost everything: up to 86% misses, but under 7% false alarms.
     - Hamza's curve always raises misses and false alarms together, so it can't model that kind of judge. His write-up flagged this limit.

7. **Few false alarms are not enough; the judge also has to find posts.**
   - Llama-70B has fewer false alarms than Sonnet (1.8% vs 3.6%), but it misses 71% of the author's posts and scores far lower.
   - Gemma-26B has the opposite problem: it finds more posts, but 28% of its "yes" answers to other authors' posts are wrong, and the frozen loop gains nothing over the cascade (−0.005).

8. **Cost.**
   - **Opus** gives the best scores (+0.063 over Sonnet with robust Rocchio), for about 2.3× Sonnet's price.
   - **The Sonnet-trained Qwen3-8B** is the best value: it cost $34.45 of Sonnet labels plus one Tinker training run. Then it needs about 11M Tinker tokens per 100 queries, and no API calls.

## Part E on the 512 real queries (frozen run)

Run once, with every setting frozen beforehand in [results/judges_real_FROZEN.md](../results/judges_real_FROZEN.md) (committed before the run). nDCG@10, with 95% CIs that resample the 55 query authors.

![Robust nDCG@10 per judge on the 512 real queries](img/judge_real_ladder.png)

![Cascade, frozen loop and robust Rocchio per judge, nDCG@10 and R@100](img/judge_real_arms.png)

| Judge | Cascade | Frozen loop (k = 25) | Robust Rocchio (k = 10) | Misses | False alarms | Precision | Cost |
|---|---|---|---|---|---|---|---|
| *LUAR alone (no judge)* | *0.207* | | | | | | |
| Qwen3-8B, untrained | 0.033 | 0.071 | 0.049 | 98.0% | 0.1% | 47.3% | ~60M Tinker tokens |
| Claude Haiku 4.5 | 0.190 | 0.231 | 0.262 | 59.4% | 7.6% | 22.5% | $32.89 |
| Gemma-4-31B | 0.244 | 0.296 | 0.325 | 40.7% | 11.0% | 22.7% | $5.69 |
| **Sonnet-trained Qwen3-8B (mine)** | **0.260** | **0.318** | **0.369** [0.323, 0.415] | 8.1% | 35.6% | 12.3% | ~60M Tinker tokens |
| *Sonnet 5.5 (Hamza's run 3)* | *0.382* | *0.562* | *0.609* | *10.6%* | *3.0%* | *61.8%* | |

| Sonnet-trained Qwen3-8B vs (robust, paired) | Difference [CI over authors] |
|---|---|
| Untrained Qwen3-8B | **+0.320** [+0.277, +0.364] |
| Gemma-4-31B | **+0.044** [+0.020, +0.069] |
| Haiku 4.5 | **+0.106** [+0.074, +0.139] |

**What the real queries show:**
1. **The synthetic findings hold.** Every prediction recorded before the run that could be checked was confirmed:
   - the judges come out in the same order;
   - the Sonnet-trained Qwen is the best judge after Sonnet, ahead of Gemma-31B and Haiku;
   - untrained Qwen falls below LUAR alone;
   - robust Rocchio beats the cascade with every judge.
2. **Sonnet's lead is much bigger on real queries.** It is about 0.24 over the Sonnet-trained Qwen on robust Rocchio, against 0.074 on synthetic. Haiku drops the most: its cascade is below LUAR alone, because it misses 59% of the true posts.
   - One possible reason is that Sonnet recognizes many of the real OBLIQ authors (Hamza's probe). This run can't separate that from other differences between real and synthetic text.
3. **My Qwen's yes-threshold doesn't transfer to real text.** The 0.6 cut, picked on synthetic blogs, gives 35.6% false alarms on real posts (7.7% on synthetic). It still misses only 8% of the true posts, and robust Rocchio absorbs much of the noise. Robust − frozen loop is +0.051, the largest of any judge, just as Hamza's curve predicts for a judge with many false alarms. The threshold stayed frozen; recalibrating it would need non-test data written like the real posts.
4. **Not run yet:** the Sonnet row as a replay of Hamza's run-3 verdicts (for paired comparisons) and the planned rerank over the Sonnet loop. Both need his cache file. The Sonnet numbers above are copied from run 3 ([results/run3_robust_FROZEN.md](../results/run3_robust_FROZEN.md)).

![Misses and false alarms per judge on the real queries](img/judge_real_errors.png)

## How the Sonnet-trained Qwen was made

This follows the plan's "fine-tune the smaller models using labels from a larger model".

- **Sonnet's labels** ([src/judge_distill.py](../src/judge_distill.py)):
  - Sonnet 5.5 (medium effort, via Prime) judged LUAR's top 50 for 400 synthetic queries, 25 posts per call with the same prompt as in the pipeline.
  - That gives 20,000 (query, post) pairs, for $34.45.
- **Which queries:**
  - The 400 queries are from Hamza's "extra" synthetic set (`rocchio_lab.py`). For each synthetic author without a query, their first post is the query and their other 9 posts are the gold.
  - Their authors are **different from the eval queries' authors** (the script checks this). The team already used these queries to choose robust Rocchio's settings.
- **How good Sonnet's labels are:**
  - It said yes to 1,822 of the 20,000 pairs; 1,315 posts were truly by the author.
  - It agrees with the true labels on 96.0% of pairs.
  - Qwen learned from Sonnet's answers, not from the true labels.
- **Training:** Qwen3-8B on Tinker with LoRA (rank 32, lr 2e-4, one epoch, batch 32), balanced so "yes" and "no" examples count equally. That's 625 steps, about 38 minutes.
- **Yes-threshold:**
  - Picked on the 100 tune queries, which were never used for training.
  - 0.6 gave the best tune cascade (0.393, with 14% misses and 8% false alarms).
- **Nothing from the eval queries or the real queries was used for training or for any choice.**

## Part D: a final listwise rerank

### What the rerank does

After the loop finishes, each query has a final ranked list of 100 posts:
1. **first**, the posts the judge said "yes" to (the plan's S₁ ∪ S₂), ordered by Rocchio score;
2. **then** posts that were never judged, by Rocchio score;
3. **last**, the posts the judge said "no" to.

nDCG@10 only scores the **top 10** of this list. So the question for part D is: can an LLM that reads the posts put a better 10 on top, in a better order?

The rerank ([src/rerank_final.py](../src/rerank_final.py)) works like this:
1. **Take the first 30 posts of the loop's final list.**
2. **Shuffle them,** so the LLM can't copy the loop's order.
3. **Send Sonnet one prompt** with the query post and the 30 shuffled posts. It asks for them ranked by how likely each was written by the query's author, judging style and not topic. This is the team's existing listwise prompt (`writing_big.ALIGNED`, from run 1).
4. **Sonnet returns an order, e.g. [17, 3, 25, …],** which is used in two ways (one call, no extra cost):
   - **free:** Sonnet's order replaces the loop's first 30;
   - **keep the judge's yes on top:** the judge's "yes" posts stay first, and Sonnet only reorders inside the "yes" group and inside the rest of the 30.
5. **Posts 31–100 keep the loop's order.**

### Why the top 30

- **It's a window bigger than the 10 that get scored.** This lets the reranker pull a good post from ranks 11–30 up into the top 10. Reranking only the top 10 could change their order, but never which posts are in it.
- **30 posts fit comfortably in one Sonnet call,** each cut to 3,000 characters.
- **I chose 30 before running, then tested 10 and 20 too** (Sonnet loop, 100 synthetic eval queries):

  | Window | Yes kept on top | Free reorder | Cost |
  |---|---|---|---|
  | Top 10 | 0.528 (+0.019 [+0.011, +0.027]) | 0.530 (+0.021 [+0.013, +0.030]) | $1.70 |
  | Top 20 | 0.531 (+0.022 [+0.008, +0.036]) | 0.530 (+0.021 [+0.005, +0.039]) | $3.14 |
  | **Top 30** | **0.536 (+0.027 [+0.014, +0.041])** | 0.528 (+0.019 [−0.001, +0.040]) | $4.62 |

  - **Every window helps.** Top 30 with the yes kept on top is best, so it is the window frozen for the real queries.
  - **The differences between windows are small** (CIs overlap).
  - **Why the window matters less than expected:** only 0.25 true posts per query sit at ranks 11–30, against 4.15 in the top 10. Most of the gain comes from ordering the top 10 better, not from pulling posts up from below. About half the true posts (≈4.2 of 9) aren't in the top 100 at all, and no reranker can reach those.

### Results

Sonnet 5.5 as the reranker, on the robust Rocchio (k = 10) loop, 100 synthetic eval queries. nDCG@10, with paired differences vs the loop alone:

| Loop (judge) | Loop alone | + rerank, free | + rerank, judge's yes kept on top | Rerank cost |
|---|---|---|---|---|
| Sonnet 5.5 | 0.509 | 0.528 (+0.019 [−0.001, +0.040]) | **0.536 (+0.027 [+0.013, +0.042])** | $4.62 |
| Opus 5.5 | 0.572 | 0.577 (+0.005 [−0.021, +0.028]) | **0.594 (+0.022 [+0.008, +0.037])** | $4.38 |

R@100 doesn't change, because only the top 30 is reordered.

**What this shows:**
- **A final rerank helps, but only if it keeps the judge's yes/no answers.** Keeping them on top gains +0.022 to +0.027, significant on both loops. Letting Sonnet reorder freely is not significant on either.
- **Why:** the yes/no answers come from 50 careful judgments, 25 posts at a time. One call that reads 30 posts at once sometimes pushes true posts down. The rerank works best for ordering posts *within* the groups the judge already made.
- **It's cheap:** about $0.045 per query for +0.027 on the Sonnet loop. Switching the loop's judge from Sonnet to Opus adds +0.063, but costs about $0.21 more per query.

### Part D on the 512 real queries: a Sonnet rerank on top of my Qwen

Hamza's Sonnet verdicts aren't shared yet, so the planned rerank (over the Sonnet loop) can't run. Instead I reranked the **Sonnet-trained Qwen's robust loop**, whose 512 real rankings were already done. This was added to the frozen plan as Addendum A **before any real rerank call**, with a synthetic check first (100 eval queries: +0.050 [+0.031, +0.070], $4.59). The settings are the same as on synthetic: Sonnet 5.5 at medium effort, top 30, same prompt, "yes kept on top" as the primary version.

| 512 real queries (CIs over 55 authors) | nDCG@10 | vs loop alone |
|---|---|---|
| My Qwen, robust loop alone | 0.369 [0.323, 0.415] | |
| + Sonnet rerank, judge's yes kept on top (primary) | **0.513** [0.462, 0.566] | **+0.145** [+0.120, +0.169] |
| + Sonnet rerank, free reorder | 0.517 [0.465, 0.570] | +0.149 [+0.124, +0.173] |
| *Sonnet judging all 50 posts, robust (run 3)* | *0.609* | |

Cost: $25.24 for 512 queries ($0.049 per query). Log: `results/judges_real_rerank_qwen8b-distill.txt`.

![Rerank gain on synthetic and real queries](img/judge_real_rerank.png)

**What this shows:**
- **The rerank fixes much of my Qwen's weakness on real text.** The gain is three times the synthetic one (+0.145 vs +0.050), as predicted in the addendum: the Qwen judge says yes to 36% of wrong posts on real text, so its top 10 holds many wrong posts that Sonnet can push down.
- **Free reorder is as good as keeping the yes answers here** (+0.149 vs +0.145). That differs from the Sonnet loop on synthetic, where free was not significant. Keeping a noisy judge's yes answers on top protects less.
- **Cheap 8B loop + one Sonnet call: 0.513**, against 0.609 when Sonnet makes all 50 judgments ($0.135 per query for the three arms of run 3). It closes about 60% of the gap between my Qwen and Sonnet, for $0.049 per query of Prime.
- **Caveat:** the reranker is Sonnet, so if Sonnet recognises some real (public) authors, the rerank benefits too. This run can't tell how much.

## Things that went wrong

- **Qwen3.8-27B: no result, $3.00 wasted.** It's a "thinking" model and used its whole answer length reasoning before giving its answers. Every reply was cut off, and the code correctly refused to count a cut-off reply as "no". A retry would need thinking turned off.
- **Qwen3-235B** is listed on Prime but isn't served, so Llama-3.3-70B took its place.
- **Opus costs more than estimated:** $0.38 per query, against about $0.25 estimated. It hit its first spend cap at 82 queries and was resumed from cache.
- **A bug in our pipeline, fixed:** on synthetic data, `qac_live.execute` never passed the Style-Embedding vectors that robust Rocchio needs, because Hamza ran robust only on real queries. `judge_ladder.py` has its own copy of `execute` that passes them.

## Also tried (not part of the main results)

I also tried two variants that used AuthBench data:
- Qwen3-8B trained on AuthBench's true labels: robust 0.365 at threshold 0.7, 0.326 at 0.85;
- Qwen3-8B trained on Sonnet's labels plus AuthBench: robust 0.454.

They're left out of the main results because this study is about OBLIQ Writing. Their result files are `results/judges/qwen8b-ft-*_eval.json` and `qwen8b-distill-ab_eval.json`.

## Costs

| Where | Spent |
|---|---|
| Prime Intellect: judge ladder, smoke tests and the failed Qwen3.8-27B | about $71 |
| Prime Intellect: Part D reranks on synthetic (top 30, the top-10/20 window test, and over my Qwen's loop) | $18.50 |
| Prime Intellect: Sonnet's labels for training Qwen (incl. a 2-query test) | $34.63 |
| Prime Intellect: real queries, Gemma-4-31B + Haiku 4.5 | $38.58 |
| Prime Intellect: real queries, Sonnet rerank over my Qwen's loop | $25.24 |
| **Prime Intellect total** | **about $188 of $300** |
| Tinker, main results: 2 threshold scans (6.0M tokens each), 2 eval runs (11.2M + 10.6M), 1 training run (24M) | about 58M tokens |
| Tinker, real queries: two Qwen3-8B judges | about 120M tokens |
| Tinker, "also tried" variants | about 96M tokens |

## Next steps

1. **Real queries, the rest:** replay Sonnet from Hamza's run-3 cache, then run the Part D rerank over the Sonnet loop, as frozen in [results/judges_real_FROZEN.md](../results/judges_real_FROZEN.md) (cap $35).
2. **A cheaper reranker on the cheap loop:** the Sonnet rerank lifts my Qwen's loop to 0.513; would Gemma-31B or a fine-tuned listwise Qwen do the same without a Sonnet call?
3. **Train Qwen on Opus's answers** instead of Sonnet's (about $80 for 400 queries). Does learning from a better judge make a better Qwen?
4. **Recalibrate the Sonnet-trained Qwen for real-style text** without touching the test queries, e.g. by picking its threshold on non-OBLIQ text written like the real posts.

## Reproduce

```bash
cd src
python judge_ladder.py run --judge prime:anthropic/claude-sonnet-5.5:medium --tag sonnet55 --max-usd 22
python judge_distill.py label --teacher prime:anthropic/claude-sonnet-5.5:medium --tag sonnet55 --max-usd 40
python judge_tinker.py --task author train --train-split distill_sonnet55 --name au8b_distill_sonnet55 --lr 2e-4   # .venv-tinker
python judge_ladder.py threshold --run au8b_distill_sonnet55          # yes-threshold on the 100 tune queries
python judge_ladder.py run --judge tinker:au8b_distill_sonnet55@0.6 --tag qwen8b-distill
python judge_ladder.py table
python rerank_final.py --run sonnet55 --model anthropic/claude-sonnet-5.5:medium --k 30 --max-usd 6
python judge_real.py run --final --tag qwen8b-distill                 # real queries, frozen plan (also: qwen8b-base, gemma4-31b, haiku45)
python judge_real.py rerank --final --loop qwen8b-distill --max-usd 30   # Addendum A
python judge_real.py summary --tags qwen8b-distill qwen8b-base gemma4-31b haiku45   # results/judges/real_summary.json
python make_judge_slides.py                                           # docs/judge_slides.pptx
```
Verdicts are cached per (query, post) in `runs/writing_synth2/judges/`, so re-running a finished judge costs nothing.
