# Rocchio variants: selection record (synthetic data only)

Recorded 2026-11-22, before any real query is judged by a new configuration. Code: `src/rocchio_lab.py`; production port: `src/feedback.py` (checked equal to the lab on every eval query, `tests/test_pipeline.py`).

## Verifier noise model

The pilot's 1,000 tune-split verdicts (`runs/writing_synth2/qac_live_tune.jsonl`) show Sonnet's false alarms cluster by author: once it wrongly accepted one post by another author, it accepted another post by that author 70% of the time (28 of 40 pairs), against a 4.2% base rate. A mixture fitted to those verdicts (`results/rocchio_lab_noise.json`): each wrong author is "confused" with the query's author with probability 0.029, and a confused author's posts are accepted at 0.886, others at 0.013; gold is missed at 0.105. Selection used this model (`confusion`), checked under uniform noise and a similarity-dependent variant (`confusion-s`).

## Protocol

- **Selection set:** 900 synthetic queries: the 100 tune-split queries plus 800 built the same way from the 800 synthetic authors without a query. Authors are disjoint from the eval split. 3 noise seeds.
- **Held-out set:** the 100 eval-split queries, scored once after selection, 20 noise seeds, plus a hybrid check that uses the live November verdicts wherever they exist (about 70% of the candidates' verdicts).
- **Baseline:** the frozen loop (Rocchio, centering, beta 2, gamma 1, 2 rounds of 25), budget 50.

## Selection (900 queries, confusion noise, paired vs the frozen loop's 0.494)

| Tweak | nDCG@10 change |
|---|---|
| CSLS hubness correction (k 10, weight 0.5-1.0) | +0.021 to +0.022 |
| Shrink beta by n / (n + 4) | +0.009 |
| beta 1, gamma 1 | +0.008 |
| 5 rounds of 10 | +0.007 |
| Consistency-weighted positives, LOO ordering, hard negatives, pseudo-relevance feedback, z-norm hubness | all negative |
| Combined: CSLS + shrink 4 (beta 2, gamma 1) | +0.027 [+0.020, +0.034] |
| + Style-Embedding 0.1, 2 rounds of 25 (candidate A) | +0.034 [+0.027, +0.042] |
| + Style-Embedding 0.05, 5 rounds of 10 (candidate B) | +0.036 [+0.029, +0.045] |

Candidate B was best under all three noise models (uniform +0.042, confusion-s +0.036).

## Held-out eval split (100 queries, scored once)

| Verifier | Cascade | Frozen loop | A | B | B - frozen loop |
|---|---|---|---|---|---|
| Perfect | 0.465 | 0.618 | 0.626 | 0.640 | +0.022 [-0.004, +0.048] |
| Uniform noise | 0.403 | 0.498 | 0.536 | 0.544 | +0.046 [+0.025, +0.068] |
| Confusion noise | 0.408 | 0.500 | 0.531 | 0.534 | +0.034 [+0.013, +0.055] |
| Confusion-s noise | 0.406 | 0.497 | 0.530 | 0.536 | +0.040 [+0.019, +0.062] |
| Hybrid (live verdicts where cached) | 0.410 | 0.479 | 0.510 | 0.515 | +0.036 [+0.011, +0.062] |

The hybrid row reproduces the live cascade and frozen loop exactly. The gains come mostly from robustness to verifier errors: with a perfect verifier they are small and not significant.

Chosen for the real test: **candidate B** (`feedback.CANDIDATE_B`). Plan: `results/run3_robust_FROZEN.md`.
