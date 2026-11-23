# Verifier-quality curve (simulation, synthetic data only)

Recorded 2026-11-23. No API calls, no real data. Code: `rocchio_lab.py curve` (refuses non-synthetic tasks); figures: `plot_verifier_curve.py`. Log: `results/verifier_curve.txt`; per-query results: `runs/writing_synth2/rocchio_lab/verifier_curve.json`. Descriptive only: no configuration was chosen from it.

**Question:** how does each system's nDCG@10 change as the verifier gets better or worse than Sonnet 5.5? This is the simulated half of the model ablation; the real half swaps Sonnet for Haiku 5.5 and Opus 5.5.

## Setup

- **Verifier model:** Sonnet's fitted confusion model (`results/rocchio_lab_noise.json`: misses 10.5% of gold; each wrong author is confused with the query's author with probability 0.029, and a confused author's posts are accepted at 0.886, others at 0.013). An **error scale x** multiplies the miss rate, the base false-alarm rate and the confusion probability. x = 1 is fitted Sonnet, x = 0 is a perfect verifier, x > 1 is weaker. A separate miss x false-alarm grid scales the two independently.
- **Arms**, frozen, budget 50: cascade (LUAR top 50, 2 x 25), frozen loop (run 2), robust Rocchio (`feedback.CANDIDATE_B`, run 3).
- **Queries:** the eval split (100 queries, never used for selection, 20 noise seeds), and the 900-query selection set (3 seeds) as a check. Robust Rocchio was selected on the selection set at x = 1, so its numbers there could favour it near x = 1. They agree with the eval split, so this bias is small.
- **Checks:** x = 1 reproduces the held-out confusion row of `results/rocchio_lab.md` exactly (0.408 / 0.500 / 0.534), and x = 0 its perfect row (0.465 / 0.618 / 0.640). Draws are shared across arms and scales, so the curves are paired.

## Main curve (eval split, nDCG@10; paired 95% CIs over queries)

![Scores and gaps along the error scale](../docs/img/verifier_curve.png)

Miss and false-alarm rates are those measured on the cascade's candidates (LUAR's top 50), the quantity to measure for a real verifier. LUAR alone scores 0.257.

| Scale x | Miss | False alarm | Cascade | Frozen loop | Robust | Robust - cascade | Loop - cascade | Robust - loop |
|---|---|---|---|---|---|---|---|---|
| 0 (perfect) | 0% | 0% | 0.465 | 0.618 | 0.640 | +0.175 [+0.135, +0.215] | +0.153 [+0.116, +0.191] | +0.022 [-0.004, +0.048] |
| 0.5 | 5.6% | 1.9% | 0.435 | 0.553 | 0.581 | +0.147 [+0.114, +0.180] | +0.118 [+0.087, +0.151] | +0.029 [+0.006, +0.051] |
| **1 (Sonnet)** | **10.6%** | **3.8%** | **0.408** | **0.500** | **0.534** | **+0.126 [+0.097, +0.157]** | **+0.092 [+0.065, +0.121]** | **+0.034 [+0.013, +0.055]** |
| 1.5 | 16.0% | 5.8% | 0.380 | 0.446 | 0.487 | +0.107 [+0.080, +0.135] | +0.065 [+0.041, +0.091] | +0.041 [+0.022, +0.061] |
| 2 | 21.5% | 7.6% | 0.354 | 0.398 | 0.442 | +0.087 [+0.064, +0.112] | +0.043 [+0.021, +0.066] | +0.044 [+0.025, +0.063] |
| 3 | 32.6% | 11.3% | 0.304 | 0.313 | 0.355 | +0.051 [+0.033, +0.071] | +0.010 [-0.007, +0.028] | +0.041 [+0.026, +0.056] |
| 4 | 42.8% | 14.9% | 0.257 | 0.246 | 0.280 | +0.024 [+0.010, +0.038] | -0.011 [-0.024, +0.003] | +0.034 [+0.022, +0.046] |
| 6 | 63.1% | 22.1% | 0.167 | 0.136 | 0.156 | -0.011 [-0.020, -0.002] | -0.031 [-0.040, -0.022] | +0.020 [+0.012, +0.028] |
| 8 | 83.9% | 28.7% | 0.075 | 0.052 | 0.057 | -0.018 [-0.023, -0.013] | -0.023 [-0.030, -0.017] | +0.006 [+0.002, +0.009] |
| random (accept 4%) | 96.3% | 4.0% | 0.034 | 0.031 | 0.039 | +0.005 [-0.002, +0.011] | | +0.007 [+0.004, +0.011] |

Scales 0.25, 0.75 and the 900-query check are in the log; the selection set gives the same shape (robust - cascade +0.153 perfect, +0.114 Sonnet, +0.049 at x = 3).

## Which error matters (eval split, 10 seeds)

![Misses vs false alarms](../docs/img/verifier_errors.png)

| | Loop - cascade | Robust - loop |
|---|---|---|
| Perfect | +0.153 | +0.022 (n.s.) |
| Misses only, x 1 / 2 / 4 (10.6% / 21.5% / 43%) | +0.138 / +0.123 / +0.086 | +0.016 / +0.007 / +0.003 (all n.s.) |
| False alarms only, x 1 / 2 / 4 / 8 (3.7% / 7.5% / 15% / 29%) | +0.105 / +0.066 / +0.033 / +0.006 | +0.042 / +0.059 / +0.061 / +0.053 (all significant) |

## Reading

- **The feedback loop's gain grows as the verifier improves.** Robust - cascade rises steadily from +0.051 at three times Sonnet's error rates to +0.126 at Sonnet to +0.175 with a perfect verifier. The loop is not a patch for a weak verifier: it turns each better verdict into more retrieved gold, because confirmed positives steer the next round. Below roughly x = 5 (about 50% misses, 18% false alarms on the cascade's candidates) the loop does worse than the cascade, since it follows wrong verdicts.
- **Robust Rocchio's changes are a patch, and they patch false alarms.** Its edge over the frozen loop is largest for a weak verifier (+0.044 at x = 2) and not significant for a perfect one (+0.022). The decomposition shows why: with misses alone robust Rocchio adds nothing (+0.003 to +0.016, n.s.), and with false alarms alone it adds +0.04 to +0.06. That is what it was designed for (`feedback.py`: CSLS, shrinkage). So a stronger verifier should make the loop matter more and the robustness tweaks matter less.
- **False alarms erode the loop's advantage much faster than misses do.** At comparable damage to the cascade, misses at 43% still leave loop - cascade at +0.086, while false alarms at 29% leave +0.006. A wrong "yes" pulls the query toward another author, while a wrong "no" only wastes a judgment. For choosing a verifier or a prompt for the loop, precision matters more than recall.

## Using the grid for Haiku and Opus

- **Prediction method:** measure the real verifier's miss and false-alarm rates on the cascade's candidates (the cascade arm alone gives them), read the predicted arm scores from the curve or the grid (the json has all 31 points), and write the predictions down **before** running the loop arms.
- **Where Sonnet sits:** on real Writing-Style, Sonnet's miss rate is 6-12% and its false alarms 3-7% on cascade candidates, close to x = 1. On AuthBench its false alarms are 10.1% and its misses about 15%, near x = 1.5-3 on this curve. But AuthBench has one positive per query, not about nine, so the curve's numbers do not transfer there directly.

## Limits

- **The scale assumes a stronger or weaker model makes Sonnet's kind of errors, just more or fewer.** A real model may differ in kind, for example by confusing authors more often but missing less. The independent miss x false-alarm grid covers part of this; the 0.886 acceptance of a confused author's posts is held fixed.
- **Synthetic data only** (`writing_synth2`, blog authors, 10 posts each). The synthetic set understates the real-data gain (`README.md`, finding 6), so absolute gaps on real queries should be larger.
- **The noise model was fitted on 1,000 pilot verdicts** (20 tune queries, 76 gold judged), so the x = 1 point is itself uncertain.
