# Frozen: query-as-classifier loop with a live Sonnet verifier, Writing-Style

Recorded 2026-11-18 by `qac_live.py select`, before the eval split is run.

- Chosen on the tune split in simulation at the verifier error rates measured in the pilot (tune queries only). Simulated tune nDCG@10 at budget 50: 0.514, vs 0.428 for today's cascade.
- Evaluation: the 100 eval-split queries of writing_synth2, run once with `qac_live.py run`; primary comparison is the loop vs today's cascade (LUAR top 50) with the same verifier, nDCG@10 at budget 50, paired bootstrap.
- Prompt: `qac_live.PROMPT` (writing_big.ALIGNED's criteria, yes/no per candidate).

config: {"method": "rocchio", "hp": {"alpha": 1.0, "beta": 2, "gamma": 1}, "budget": 50, "batch": 25, "model": "anthropic/claude-sonnet-5.5", "effort": "medium", "verifier_miss_tune": 0.1053, "verifier_false_alarm_tune": 0.0422}

## Outcome (eval split, run once on 2026-11-18)

- nDCG@10 at budget 50: today's cascade 0.410, loop (Rocchio) 0.479; difference +0.068 [+0.037, +0.101], better on 43 queries, worse on 25.
- Gold found within budget: 36.0% vs 45.6%. R@100: 0.426 vs 0.516. First stage alone: 0.257.
- Live verifier error rates on eval: misses 8.6–9.0% of gold; false alarms 4.1% on the cascade's candidates, 5.9% on the loop's.
- The simulation at the tune-measured error rates predicted +0.091 [+0.058, +0.125].
- Cost: $13.02 for both methods on 100 queries; one method alone costs about $0.086/query (50 judged docs).
- Full log: results/qac_live_writing_synth2.txt; per-query: runs/writing_synth2/qac_live_eval.json.

## Real-query run (recorded 2026-11-18, before any real query is judged)

- **Queries:** the 512 real Writing-Style queries (OBLIQ-Bench `analogues/writing`), in the fixed order `np.random.default_rng(0).permutation(sorted query ids)`, up to 8 at a time. A query counts only if both arms complete it, so the completed set is a random sample of the 512.
- **Stopping rule:** stop when the OpenRouter credit runs out (a cap of $19.85 in recorded per-call cost; $20.26 of credit is left, and OpenRouter bills exactly the recorded cost) or all 512 are done. Checkpoints are printed after every chunk, but only the budget decides when to stop.
- **Arms, both unchanged from above:** today's cascade (yes/no verdicts on the LUAR top 50) and the frozen loop (config line above). Same prompt, model and effort; within a query each document is judged once and the verdict is shared by both arms.
- **Primary analysis:** loop − cascade, nDCG@10 at budget 50, paired bootstrap over the completed queries. Synthetic eval gave +0.068 [+0.037, +0.101].
- **Context only, not paired:** the repo's frozen real system (LUAR + Sonnet listwise rerank of the top 50) scored 0.360 on all 512 queries. LUAR alone scored 0.207 / 0.376, which this pipeline reproduces exactly.
- **Command:** `OBLIQ_TASK=writing python qac_live.py final --final --max-usd 19.85`. Log: `results/qac_live_writing_final.txt`. Checkpoints: `runs/writing/qac_live_final_queries.jsonl` (one line per completed query) and `runs/writing/qac_live_final.jsonl` (every verdict).

### Outcome (real queries, 2026-11-18): stopped by the budget after 141 of 512

- The completed queries are exactly the first 141 of the fixed order. On them, LUAR alone scores 0.209 against 0.207 on all 512, so the subset is representative on that measure.
- **nDCG@10 at budget 50:** today's cascade 0.404, loop 0.603. Difference **+0.198 [+0.160, +0.237]**; the loop was better on 98 queries and worse on 19.
- **Gold found within budget:** 30.9% vs 55.1%. **R@100:** 0.421 vs 0.640.
- **Verifier error rates:** misses 6.3% / 10.3% of gold, false alarms 3.0% / 4.8% (cascade / loop candidates).
- **Cost:** $19.71 for 563 calls ($0.140/query for both arms together).
- **Integrity checks passed:** completed set equals the order prefix; 50 unique, non-excluded docs per arm; every verdict comes from the cache; no doc judged twice; the cascade judged exactly LUAR's top 50; nDCG recomputed from the saved rankings matches.
- **Not paired:** the repo's frozen listwise system scored 0.360 on all 512.
- **To finish the remaining 371 queries with the same frozen config:** rerun the command with a higher `--max-usd`. It resumes from the checkpoints.

### Resumed (2026-11-18, at the user's request): cap raised to the key's full remaining credit

- The config, query order and arms are unchanged. Stopping is still decided by money alone: the cap is now the key's remaining credit, $20.25 in recorded cost, instead of $19.85.
- **Final (credit exhausted):** 144 of 512 queries, the first 144 of the fixed order. Cascade 0.408, loop 0.607: **+0.199 [+0.162, +0.238]**, better on 100, worse on 19. Gold found within budget 31.2% vs 55.3%; R@100 0.422 vs 0.645. Spent $20.13 in total.
