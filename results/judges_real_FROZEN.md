# Frozen plan: judges of different sizes and a final rerank on the real Writing-Style queries (parts E and D)

**Status: APPROVED by Alain, 2026-12-06, before any run on a real query.** Opus 5.5 is excluded to stay within budget.
Written 2026-12-06 by Alain, before any of these judges has seen a real query. Every setting here was chosen on synthetic data only ([docs/judge_ladder.md](../docs/judge_ladder.md)); no setting may change after the run starts. Every result is reported, whatever it is.

## Why

On the 100 synthetic eval queries, the judge was the biggest lever in the pipeline. Robust Rocchio scored 0.108 with untrained Qwen3-8B and 0.509 with Sonnet. My Sonnet-trained Qwen3-8B scored 0.435, ahead of Haiku 4.5 (0.340) and Gemma-4-31B (0.357). A final Sonnet rerank that keeps the judge's yes answers on top added +0.027.

This run checks whether those findings hold on the 512 real queries. There, Sonnet + robust Rocchio scores 0.609 (Hamza's run 3).

## What runs

- **Queries:** all 512 real queries (OBLIQ-Bench `analogues/writing`), in run 2's fixed order (`np.random.default_rng(0).permutation(sorted query ids)`, as in `qac_live.data_real`), up to 8 at a time. A query counts only if every arm finishes it, so the finished set is always a prefix of that order, which makes it a random sample.
- **Pipeline:** unchanged from runs 2 and 3. LUAR-MUD first stage, Style-Embedding vectors for robust Rocchio, the frozen prompt (`verifier.PROMPT`, 25 posts per call), 50 judgments per query per arm. Three arms:
  - **cascade:** yes/no on LUAR's top 50;
  - **frozen loop (k = 25):** Rocchio, 2 rounds of 25;
  - **robust Rocchio (k = 10):** `feedback.CANDIDATE_B`, 5 rounds of 10.
- **Judges (part E), settings fixed on synthetic data:**

  | Judge | How it runs | Setting | Estimated cost (512 queries) |
  |---|---|---|---|
  | **Sonnet-trained Qwen3-8B** | Tinker sampler `au8b_distill_sonnet55` | yes if p(yes) ≥ **0.6** (picked on the 100 synthetic tune queries) | ~55M Tinker tokens |
  | Qwen3-8B, untrained | Tinker base model | yes if p(yes) ≥ **0.85** (picked on tune) | ~55M Tinker tokens |
  | Gemma-4-31B | Prime, `google/gemma-4-31b-it` | default | ~$6 |
  | Claude Haiku 4.5 | Prime, `anthropic/claude-haiku-4.5` | default | ~$32 |
  | Claude Sonnet 5.5 (reference) | **Hamza's run-3 verdicts, replayed** (`runs/writing/qac_live_run3.jsonl`) | medium effort, as in run 3 | $0 if his files arrive |

  Opus 5.5 is **not** in this run: about $200 for 512 queries is more than the remaining Prime budget.
- **Final rerank (part D):** after the Sonnet loop, Sonnet 5.5 (medium effort, via Prime) reranks the robust arm's top 30 in one call per query.
  - It uses the run-1 listwise prompt (`writing_big.ALIGNED`), with candidates shuffled by a per-query seed (`rerank_final.py`, unchanged).
  - **Primary version: "judge's yes kept on top"**, the version that won on synthetic. The "free" version comes from the same call and is reported too.
  - **Window: top 30, chosen on synthetic data on 2026-12-06** by the rule "pick the window that wins on the 100 synthetic eval queries" (Sonnet loop, yes kept on top):

    | Window | nDCG@10 | vs loop alone (0.509) |
    |---|---|---|
    | Top 10 | 0.528 | +0.019 [+0.011, +0.027] |
    | Top 20 | 0.531 | +0.022 [+0.008, +0.036] |
    | **Top 30** | **0.536** | **+0.027 [+0.014, +0.041]** |

    The differences between windows are small, and their CIs overlap.
  - The rerank needs the Sonnet loop's real rankings, so it runs only after the Sonnet row (Hamza's cache). Estimated cost ~$30.

## Analysis (fixed now)

- **Primary (E):** robust-arm nDCG@10 for each judge. Paired differences on the same queries, with 95% CIs from a bootstrap that resamples the 55 **authors** (as in run 3, because queries cluster by author). The query-level bootstrap is reported too.
  1. Sonnet-trained Qwen − Haiku 4.5
  2. Sonnet-trained Qwen − Gemma-4-31B
  3. Sonnet-trained Qwen − Sonnet 5.5
  4. Sonnet-trained Qwen − untrained Qwen
- **Primary (D):** rerank with yes kept on top − robust Sonnet loop alone, same CIs.
- **Secondary:**
  - cascade and frozen-loop scores per judge;
  - robust − cascade and robust − frozen loop per judge;
  - each judge's misses, false alarms and precision on the cascade's candidates;
  - R@100 and gold found within the 50 judgments;
  - LUAR alone (0.207) as the no-judge line.

## Predictions (from the synthetic results, written before the run)

1. **The order of the judges is the same as on synthetic:** Sonnet > Sonnet-trained Qwen > Gemma-4-31B ≈ Haiku > untrained Qwen.
2. **Untrained Qwen3-8B scores below LUAR alone** (0.207) in every arm.
3. **The Sonnet-trained Qwen beats Haiku and Gemma-31B** on robust Rocchio (synthetic: +0.095 and +0.078), and scores below Sonnet (synthetic: −0.074).
4. **Robust − cascade is positive for every judge except perhaps untrained Qwen,** and largest for Sonnet.
5. **The rerank with yes kept on top beats the loop alone** (synthetic: +0.027). The free version gains less.
6. **Gaps may be larger than on synthetic.** Run 3's real-query gains were larger than synthetic ones.
   - Hamza's probe (`results/author_recognition_probe.md`) found Sonnet can name many OBLIQ Writing authors, so the Claude judges may also gain from memorization on real queries.
   - The Qwen judges learned only from synthetic blog authors.
   - If Sonnet's lead over the Sonnet-trained Qwen is clearly bigger on real queries than on synthetic (−0.074), memorization is a possible reason. It would not be proof.

## Budget and stopping rule

- **Prime caps:**

  | Item | Cap |
  |---|---|
  | Gemma-4-31B | $8 |
  | Haiku 4.5 | $40 |
  | Sonnet rerank | $35 |
  | **Total** | **$83** of the ~$185 remaining |

  A judge stops when its cap is reached. No query starts unless the budget can finish it, and a judge that stops early is reported on its finished prefix.
- **Tinker:** about 110M tokens for the two Qwen judges, checked against the balance before starting.
- **Sonnet verdicts:** replayed from Hamza's cache only. If his files don't arrive, the Sonnet row and the rerank wait. The other judges can still run, because they don't need it.
- **Re-runs:** a judge is re-run only after a crash, and it resumes from its checkpoint. Its settings are never changed.

## Integrity checks (after the run)

- **Sonnet replay:** reproduces run 3 exactly (cascade 0.382, loop 0.562, robust 0.609, same verdicts).
- **Finished queries:** for every judge, the finished set equals the prefix of the order.
- **Judgments:** every arm judged 50 unique, non-excluded documents per query; the cascade judged exactly LUAR's top 50.
- **Scores:** nDCG recomputed from the saved rankings matches the logged values.
- **No label leakage:** gold is used only for scoring. The judges see only query and candidate texts.

## Provenance: what was known when these settings were fixed

- **Known:** only the team's aggregate real-query results (runs 1-5, e.g. robust 0.609, cascade 0.382). No per-query real results, real verdicts or real gold were looked at.
- **Every setting comes from synthetic data:**
  - the judge list;
  - the Tinker yes-thresholds (0.6 and 0.85, from the 100 synthetic tune queries);
  - the Sonnet-trained Qwen's training data (400 synthetic "extra" queries, authors disjoint from the eval split);
  - the rerank window (30), prompt and primary version (yes kept on top).
- **No judge in this plan has seen a real query or a real document during training.**

## Commands

Code: [src/judge_real.py](../src/judge_real.py). It refuses to run without `--final`, without "Status: APPROVED" above, or with a judge or cap that is not in the config line below.
```
python judge_real.py run --final --tag qwen8b-distill          # Tinker (cap $0: no Prime spend)
python judge_real.py run --final --tag qwen8b-base
python judge_real.py run --final --tag gemma4-31b --max-usd 8
python judge_real.py run --final --tag haiku45 --max-usd 40
python judge_real.py run --final --tag sonnet55                # replay only; stops on any uncached doc
python judge_real.py rerank --final --max-usd 35
python judge_real.py report --tags qwen8b-distill qwen8b-base gemma4-31b haiku45 sonnet55
```
Checkpoints: `runs/writing/judges/<tag>_real_queries.jsonl`. Logs: `results/judges_real_<tag>.txt`.

config: {"queries": "all 512 real, run-2 order (seed 0)", "arms": {"cascade": {"schedule": [25, 25]}, "loop": {"method": "rocchio", "hp": {"alpha": 1.0, "beta": 2, "gamma": 1}, "schedule": [25, 25]}, "robust": {"alpha": 1.0, "beta": 2.0, "gamma": 1.0, "shrink": 4.0, "hub_k": 10, "hub_w": 0.5, "style_w": 0.05, "schedule": [10, 10, 10, 10, 10]}}, "budget": 50, "judges": {"qwen8b-distill": "tinker:au8b_distill_sonnet55@0.6", "qwen8b-base": "tinker:base@0.85", "gemma4-31b": "prime:google/gemma-4-31b-it", "haiku45": "prime:anthropic/claude-haiku-4.5", "sonnet55": "replay runs/writing/qac_live_run3.jsonl"}, "rerank": {"loop": "sonnet55", "model": "anthropic/claude-sonnet-5.5", "effort": "medium", "arm": "robust", "k": 30, "prompt": "writing_big.ALIGNED", "primary": "verdicts"}, "caps_usd": {"qwen8b-distill": 0, "qwen8b-base": 0, "sonnet55": 0, "gemma4-31b": 8, "haiku45": 40, "rerank": 35}}

## Outcome (2026-12-06/07): four judges done on all 512 real queries; Sonnet row and rerank wait for Hamza's cache

Prime spend: Gemma-4-31B $5.69 (cap $8), Haiku 4.5 $32.89 (cap $40). Tinker: ~60M prompt tokens per Qwen judge. Full report: `results/judges_real_report.txt`; logs `results/judges_real_<tag>.txt`.

| 512 real queries, nDCG@10 (95% CI over 55 authors) | Cascade | Frozen loop | Robust Rocchio | Misses | False alarms | Precision |
|---|---|---|---|---|---|---|
| LUAR alone (no judge) | 0.207 | | | | | |
| Qwen3-8B, untrained | 0.033 | 0.071 | 0.049 [0.038, 0.062] | 98.0% | 0.1% | 47.3% |
| Claude Haiku 4.5 | 0.190 | 0.231 | 0.262 [0.223, 0.306] | 59.4% | 7.6% | 22.5% |
| Gemma-4-31B | 0.244 | 0.296 | 0.325 [0.278, 0.374] | 40.7% | 11.0% | 22.7% |
| **Sonnet-trained Qwen3-8B** | **0.260** | **0.318** | **0.369 [0.323, 0.415]** | 8.1% | 35.6% | 12.3% |
| Sonnet 5.5 (run 3, not replayed yet) | 0.382 | 0.562 | 0.609 | 10.6% | 3.0% | 61.8% |

- **Primary (E), robust, paired, CIs over authors / queries:**

  | Sonnet-trained Qwen3-8B vs | Difference |
  |---|---|
  | Untrained Qwen3-8B | **+0.320** [+0.277, +0.364] / [+0.296, +0.343] |
  | Gemma-4-31B | **+0.044** [+0.020, +0.069] / [+0.025, +0.063] |
  | Haiku 4.5 | **+0.106** [+0.074, +0.139] / [+0.086, +0.127] |
  | Sonnet 5.5 | not run yet: needs the run-3 cache. Unpaired, 0.369 vs 0.609. |

- **Secondary, robust − cascade / loop − cascade / robust − loop (CIs over authors):**
  - Sonnet-trained Qwen: +0.109 [+0.087, +0.131] / +0.057 [+0.038, +0.077] / +0.051 [+0.039, +0.064]
  - Gemma-31B: +0.081 [+0.058, +0.106] / +0.052 [+0.030, +0.074] / +0.029 [+0.015, +0.044]
  - Haiku: +0.073 [+0.056, +0.092] / +0.041 [+0.026, +0.056] / +0.032 [+0.021, +0.044]
  - untrained Qwen: +0.016 [+0.008, +0.025] / +0.038 [+0.026, +0.049] / −0.022 [−0.031, −0.012]
- **Predictions:**
  1. Judge order Sonnet > Sonnet-trained Qwen > Gemma ≈ Haiku > untrained Qwen: **confirmed in order**. Gemma and Haiku are not about equal, though: Haiku is clearly worse (−0.063 [−0.092, −0.035]).
  2. Untrained Qwen below LUAR alone in every arm: **confirmed** (0.033 / 0.071 / 0.049).
  3. Sonnet-trained Qwen beats Haiku and Gemma, and stays below Sonnet: **confirmed** (the Sonnet comparison is unpaired until the replay).
  4. Robust − cascade positive for every judge: **confirmed**, including untrained Qwen (+0.016). It is largest for the Sonnet-trained Qwen among the judges run here; Sonnet's run 3 gave +0.227.
  5. Rerank: the planned one (over the Sonnet loop) is pending. Addendum A's rerank (over my Qwen's loop) is reported below.
  6. Larger gaps on real queries than on synthetic: **confirmed**. Robust Sonnet − Sonnet-trained Qwen is about 0.24 here, against 0.074 on synthetic. Memorization is one possible reason (see the plan); this run cannot separate it from other differences between real and synthetic text.
- **Unexpected:** the Sonnet-trained Qwen's yes-threshold (0.6, picked on synthetic) is far too permissive on real text. It gives 35.6% false alarms, against 7.7% on synthetic. It still ranks first among the non-Sonnet judges because it misses only 8.1% of gold, and robust Rocchio absorbs part of the noise. Robust − loop is largest for it (+0.051), as Hamza's curve predicts for a judge with many false alarms. The threshold stays frozen, and this is reported as is.
- **Integrity checks, all passed for all four judges:**
  - the finished set is all 512 queries, in order;
  - every arm judged 50 unique documents per query;
  - the cascade judged exactly LUAR's top 50 on 512 of 512 queries;
  - no banned document was judged.
- **Operational note:** both Tinker judges first stopped on expired Tinker sessions before finishing any query, and the untrained one later stalled on a hung request. `judges.TinkerVerifier` now reconnects on an expired session or a 3-minute timeout. The judge, prompt and threshold are unchanged. The runs resumed from their checkpoints.

## Addendum A (2026-12-06, written before any real rerank call): rerank on top of the Sonnet-trained Qwen

Hamza's Sonnet cache has not arrived, so the planned rerank (over the Sonnet loop) cannot run yet. This addendum adds a second rerank, over the **Sonnet-trained Qwen3-8B's robust arm**, whose 512 real rankings are already done. Everything else is the plan's rerank, unchanged: Sonnet 5.5 at medium effort, top 30, the `writing_big.ALIGNED` prompt, shuffled candidates, one call per query. The primary version is "verdicts", which keeps the judge's yes answers on top.

- **Synthetic evidence (100 eval queries, before this addendum):** verdicts +0.050 [+0.031, +0.070], free +0.048 [+0.022, +0.073], $4.59 (`results/judges/rerank_qwen8b-distill_robust_claude-sonnet-5.5-medium_k30_eval.json`).
- **Prediction:** a positive gain on real queries, probably larger than on synthetic. The Qwen judge says yes to 36% of wrong-author posts on real text, so many of the posts it ranks on top are wrong, and Sonnet can reorder them. "Free" may beat "verdicts" here for the same reason. Both are reported; verdicts stays primary.
- **Cap:** $30 (estimated ~$24).

addendum: {"rerank_loops": {"qwen8b-distill": {"cap_usd": 30}}}

### Outcome of Addendum A (2026-12-07)

512 of 512 real queries reranked, $25.24 (cap $30). CIs over the 55 authors.

| Robust arm of the Sonnet-trained Qwen | nDCG@10 | vs loop alone |
|---|---|---|
| loop alone | 0.369 [0.323, 0.415] | |
| **+ Sonnet rerank, yes kept on top (primary)** | **0.513 [0.462, 0.566]** | **+0.145 [+0.120, +0.169]** |
| + Sonnet rerank, free reorder | 0.517 [0.465, 0.570] | +0.149 [+0.124, +0.173] |

- **Prediction:** positive and larger than on synthetic (+0.050): **confirmed**, about three times as large. Free reorder is about equal to verdicts here (predicted "may beat"): not distinguishable.
- Same caveat as for the Sonnet judge: the reranker is Sonnet, which may recognise some real authors.
- Log: `results/judges_real_rerank_qwen8b-distill.txt`. Checkpoint: `runs/writing/judges/rerank_qwen8b-distill_k30_real.jsonl`.

