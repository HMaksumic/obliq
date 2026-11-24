# Fine-tuning a small relevance judge for implicit stance

2026-11-24 · Alain Irakarama

## Summary

A Qwen3-8B judge fine-tuned with LoRA on Tinker closes most of its gap to Claude Sonnet 5.5 on the one skill where the untrained model fails: telling a tweet that takes a stance *implicitly* from one that states it *outright*.

| Held-out synthetic Twitter pairs, AUC | Implicit vs explicit | Implicit vs on-topic rejected | Implicit vs random |
| --- | --- | --- | --- |
| Qwen3-8B, untrained (8,609 pairs) | 0.721 | 0.899 | 0.976 |
| **Qwen3-8B, fine-tuned (8,609 pairs)** | **0.840** | **0.940** | **0.992** |
| Gain, 95% CI (query bootstrap) | **+0.119 [+0.080, +0.159]** | +0.041 [+0.026, +0.056] | +0.016 [+0.010, +0.023] |

On the 397 pairs that Sonnet also judged, the fine-tuned judge scores 0.827 on implicit vs explicit against Sonnet's 0.850. The difference, −0.023 [−0.095, +0.043], is not significant. The untrained judge scores 0.660 on the same pairs, so fine-tuning closes about 88% of the gap to Sonnet on this skill.

- **Why it matters:** without Sonnet at query time, our Twitter system falls from .198 to .070 nDCG@10. These results suggest the cheap judge's main weakness is the implicit/explicit distinction, and that training data fixes much of it.
- **What it does not show yet:** an end-to-end retrieval gain. The judge has not been plugged into the cascade, and the real queries have not been run.

## The question

The progress report's second open direction: frontier models can judge oblique relevance, but can a small local model? Our cascade already uses Qwen3-8B as a screening judge with a carefully written prompt, and it is much weaker than Sonnet. We asked two narrower questions:

1. **Where** does the small judge fail? Is it the topic, the stance, or how the stance is expressed?
2. Can **fine-tuning**, rather than prompting, close that gap, using only labels our synthetic sets already contain?

## Data

Everything comes from the synthetic Twitter tuning set (`synthetic/twitter_synth2`, built by `src/synth_twitter.py` and `src/tw_implicit.py`). The 281 real Twitter queries are never read.

Each example is a (search request, tweet, Yes/No) pair of one of four kinds:

| Kind | Answer | Meaning | Source of the label |
| --- | --- | --- | --- |
| `pos` | Yes | Takes the stance implicitly | Sonnet grade 2 for the stance, and Opus labels it implicit (`qrels_impl.tsv`) |
| `explicit` | No | Takes the stance but states it outright | In `qrels.tsv`, not in `qrels_impl.tsv` |
| `judged` | No | On topic; Sonnet read it and gave grade 0 or 1 | The rebuilt judging pool, minus all positives |
| `random` | No | Unrelated tweet | 10 random tweets per query |

An example query (`t0161`, "users are implicitly arguing that the superpower is faltering … against the Persian adversary"):

| Kind | Tweet |
| --- | --- |
| `pos` | "@Polymarket Yep The US is losing to Iran . ." |
| `explicit` | "@IndiaTales7 US is fkd , they wont be able to manage Iran" |
| `judged` | "@jimNjue_ Yep hence the blackmail to attack iran" |
| `random` | "🚨 Missile from Iran Targeting deeper in Israel" |

**Rebuilding the judged pool.** The file with Sonnet's grades for each pooled tweet was not committed. We rebuilt the pool exactly as `synth_twitter.py pool` built it: the top 31 of dense retrieval on the request, the seed tweet's dense neighbours, and BM25 on the seed, all with Qwen3-Embedding-0.6B. The rebuilt pool contains 98.6% (3,138 of 3,183) of the committed positives. The small gap comes from embedding on Apple MPS rather than the team's V100s.

**Split.** We reuse the split in `src/qac_sim.py`: the 175 queries with implicit gold, sorted by id, permuted with seed 0 and halved. That keeps every judge out of the queries Hamza's feedback loop is evaluated on.

| Split | Queries | Pairs | pos | explicit | judged | random |
| --- | --- | --- | --- | --- | --- | --- |
| tune (training) | 87 | 8,717 | 759 | 1,189 | 5,899 | 870 |
| eval (held out) | 88 | 8,609 | 673 | 859 | 6,197 | 880 |

Queries never cross the split, but 46 positive tweets appear under both a tune query and an eval query, out of about 1,400.

## Method

**Judge.** The prompt is the team's existing "implicit" Twitter judge prompt from `src/qwen_rerank.py`, imported unchanged. The score is p(yes) = sigmoid(logsumexp(logp Yes, yes) − logsumexp(logp No, no)) at the first answer token, the same readout as `qwen_rerank.Judge`. So the untrained row is our current local screen.

**Fine-tuning.** LoRA rank 32 on Qwen3-8B through Tinker's `forward_backward`/`optim_step` API:
- Cross-entropy on the single answer token only.
- Classes weighted equally (Yes 5.2×, No 0.55×), because only 1 pair in 11 is a Yes.
- Adam, batch 32, one epoch, linear learning-rate decay.

**Sonnet reference.** Claude Sonnet 5.5 through OpenRouter, given the same system prompt and question, asked for `{"answer", "confidence"}`, with no extended thinking. p(yes) is the confidence for a Yes and one minus it for a No.

**Metrics.** We report AUC overall and separately for positives against each negative kind, since each kind tests a different skill. Confidence intervals come from a bootstrap over queries (1,000 resamples), paired where two judges are compared on the same pairs.

## Results

### 1. The untrained judge fails on one specific skill

On a stratified pilot of 400 eval pairs (100 of each kind):

| Untrained Qwen3-8B | AUC | Mean p(yes) |
| --- | --- | --- |
| Implicit (should be Yes) | — | 0.89 |
| vs random | 0.965 | 0.09 |
| vs judged (on topic) | 0.883 | 0.26 |
| vs **explicit** | **0.666** | **0.67** |

The model knows what the tweet is about and whether it takes the stance. But it answers Yes to outright statements two times in three, although its prompt tells it to answer No to them.

A second check agrees. On the 100 pairs of `src/extractability.py` (50 queries, each an implicit positive against the top dense-ranked tweet that is not a positive, so no explicit negatives), untrained Qwen matches Sonnet: AUC 0.867 vs 0.886, a gap within noise (`src/judge_vs_sonnet.py`). The weakness is the implicit/explicit distinction, not topic or stance.

### 2. Learning rate: the pilots

Each pilot trained on 2,000 of the tune pairs (193 pos, 266 explicit, 1,354 judged, 187 random) and was scored on the same 400 eval pairs.

| Learning rate | AUC overall | vs explicit | vs judged | Behaviour |
| --- | --- | --- | --- | --- |
| Untrained | 0.838 | 0.666 | 0.883 | — |
| 7.5e-4 (Tinker cookbook default) | 0.613 | 0.616 | 0.575 | Diverged: loss spiked to 21.6 at step 4, whole batches flipped between all-Yes and all-No, and the model ended at p(yes) ≈ 0.45 for every pair |
| **1e-4** | **0.853** | 0.666 | **0.911** | Stable; small gains, none on explicit |
| 3e-5 | 0.838 | 0.665 | 0.884 | Stable; ranking unchanged, only less eager to say Yes |

The cookbook default assumes loss spread over many tokens. Here all of the loss sits on one token, and positives carry 5× weight, so the same rate makes far larger updates. One run at 3e-5 also stopped once with a Tinker "response expired" error when the laptop slept; it was rerun under `caffeinate`.

### 3. Full training closes most of the gap

1e-4 on all 8,717 tune pairs (273 steps, 2.58M tokens, 16 minutes). The training loss was stable throughout: maximum 2.49, final average 0.37. Scored on all 8,609 eval pairs:

| Judge | AUC overall | vs explicit | vs judged | vs random | Mean p(yes): pos / explicit / judged / random |
| --- | --- | --- | --- | --- | --- |
| Untrained | 0.888 | 0.721 | 0.899 | 0.976 | 0.92 / 0.69 / 0.29 / 0.07 |
| **Fine-tuned** | **0.935** | **0.840** | **0.940** | **0.992** | 0.80 / 0.45 / 0.17 / 0.03 |

The full eval set has fewer explicit tweets per query than the stratified pilot. That is why the untrained model's explicit AUC is 0.721 here and 0.666 there.

### 4. Against Sonnet, on the same 397 pairs

Sonnet's first run cut off 77 replies at a 50-token limit, and they were mostly hard cases (34 pos, 29 explicit, 2 random). Dropping them would have flattered Sonnet, so we raised the limit and judged them again. Three remained unanswered and are dropped for every judge.

| Same 397 eval pairs | AUC overall | vs explicit | vs judged | vs random |
| --- | --- | --- | --- | --- |
| Qwen3-8B untrained | 0.836 | 0.660 | 0.882 | 0.965 |
| Qwen3-8B fine-tuned, 2k pairs | 0.851 | 0.659 | 0.909 | 0.983 |
| **Qwen3-8B fine-tuned, 8.7k pairs** | **0.915** | **0.827** | 0.935 | 0.981 |
| Claude Sonnet 5.5 | 0.940 | 0.850 | 0.969 | 0.999 |

Fine-tuned (8.7k) minus Sonnet, vs explicit: −0.023 [−0.095, +0.043].

The pilot with 2,000 pairs did not move the explicit AUC at all; the run with 8,717 pairs, about 4× more explicit examples, moved it most of the way to Sonnet. Data, not the learning rate alone, made the difference.

## Caveats

- **The learning rate was chosen on eval pairs.** The 400 pilot pairs come from the eval split, and the full eval set contains them. Only three rates were tried, and the chosen one did not change the explicit AUC in the pilot. The selection effect is probably small, but it is not zero. A clean replication would choose on a slice of the tune queries.
- **Synthetic queries only.** The labels are LLM-made (Sonnet for stance, Opus for implicit), and some are debatable: the `pos` example above is close to an outright statement. The judge learns to agree with Opus's notion of implicit, which is also how the benchmark's gold was built, but that is an assumption.
- **Sonnet partly made the labels.** Its 0.969 on judged negatives is partly agreement with itself. The implicit/explicit labels come from Opus, so the explicit comparison is the fairer one.
- **Sonnet ran without thinking and gives a stated confidence, not a token probability.** With thinking it might score higher. The comparison covers 397 pairs, so its confidence interval is wide.
- **One seed, one training run** at full size.
- **Not yet shown:** that a better judge improves retrieval. The cascade ranks the top 1,000 first-stage candidates, which mix all four kinds in different proportions.

## Next steps

1. **End to end, synthetic.** Rerank the first stage's top K on the 88 eval queries with the untrained and fine-tuned judges, and measure nDCG@10 against `qrels_impl.tsv`.
2. **Model size.** The same recipe on Qwen3.5-4B, Qwen3.5-9B and Qwen3.8-27B, all available on Tinker: does the gain hold or shrink as the base model grows?
3. **With Hamza's loop.** Replace the Sonnet verifier in `src/qac_live.py` with the fine-tuned judge, which costs nothing per call, and spend a much larger verification budget.
4. **One frozen real run.** Freeze the configuration, record it in `results/`, and score the real Twitter queries once.

## Cost

The whole study cost **$3.23** in API credit.

| Item | Cost |
| --- | --- |
| Tinker, all training and scoring | **$2.50** (Tinker console balance, $250.00 → $247.50) |
| OpenRouter, Sonnet reference (smoke test, 400 pairs, re-run of 77) | **$0.73** (matches the per-call costs the script logged) |
| Local M3 Pro: embedding the 72k tweets | about 35 minutes, free |

Tinker token volume:
- training: 3 pilots × 0.59M tokens, plus the 2.58M-token full run;
- sampling: about 0.12M tokens per 400-pair scoring (7 runs), plus 2 × 2.54M for the full eval.

For scale: scoring the 8,609 eval pairs once with Sonnet, at the $0.0012 per pair we measured, would cost about $10. All of the Tinker work, including two full-eval scorings and four training runs, cost $2.50 together. A fine-tuned judge running on the team's own GPUs costs nothing per call.

## Reproducing

```bash
uv venv -p 3.12 .venv-tinker && VIRTUAL_ENV=.venv-tinker uv pip install tinker tinker-cookbook \
    torch sentence-transformers bm25s PyStemmer scikit-learn numpy
./src/get_data.sh            # or only the Twitter part; then:
./src/link_synthetic.sh
cd src
python judge_data.py embed   # Qwen3-Embedding-0.6B over the 72k tweets (local GPU / MPS)
python judge_data.py pool    # rebuild the judging pool; prints the coverage check
python judge_data.py pairs   # judge/pairs_{tune,eval}.jsonl and judge/split.json
# TINKER_API_KEY set:
python judge_tinker.py score --model Qwen/Qwen3-8B --split eval --tag base8b_evalfull
python judge_tinker.py train --model Qwen/Qwen3-8B --name tw8b_full_lr1e-4 --lr 1e-4
python judge_tinker.py score --model Qwen/Qwen3-8B --ckpt tw8b_full_lr1e-4 --split eval --tag tw8b_full_lr1e-4_evalfull
# OPENROUTER_API_KEY set:
python judge_sonnet.py --pairs scores_base8b_pilot400.jsonl --tag sonnet_pilot400
python judge_vs_sonnet.py
```

| Path | Contents |
| --- | --- |
| `src/judge_data.py` | Embedding, pool rebuild and pair construction |
| `src/judge_tinker.py` | Tinker LoRA training and p(yes) scoring; per-kind AUC report |
| `src/judge_sonnet.py` | Sonnet pointwise judge through OpenRouter, with a spend cap |
| `src/judge_vs_sonnet.py` | Head-to-head on the extractability pairs |
| `judge/` | Split, per-pair scores, `results.jsonl`, raw Sonnet replies, and each run's config, loss log and checkpoint path |
| `judge/pairs_{tune,eval}_ids.tsv` | The exact pairs (query, tweet id, kind, label). The full `pairs_*.jsonl` with texts are not committed; `judge_data.py pairs` regenerates them |
