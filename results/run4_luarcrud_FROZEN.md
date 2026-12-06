# Frozen: run 4, LUAR-CRUD in place of LUAR-MUD, real Writing-Style queries

Recorded 2026-12-01, before any real query is judged in LUAR-CRUD space.

- **Why:** on the synthetic selection set (`results/attribute_encoding_writing_synth2.txt`), LUAR-CRUD had the largest feedback gain of five spaces (robust - cascade +0.120 under the confusion verifier, LUAR-MUD +0.108), but a lower first stage (0.212 vs 0.263) and a lower robust score (0.474 vs 0.525). This run asks whether that holds on the real queries with the live verifier.
- **Queries:** all 512 real queries, in run 2's fixed order (`np.random.default_rng(0).permutation(sorted query ids)`), up to 8 at a time. A query counts only if both arms complete it, so the completed set is a prefix of that order: a random sample.
- **Representation:** LUAR-CRUD (`rrivera1849/LUAR-CRUD`, revision `8b36ce7f`), embedded exactly as LUAR-MUD (`embed.py luar_crud`: one 512-token episode per snippet, L2-normalized). Everything else is unchanged from run 3, including Style-Embedding fused at weight 0.05.
- **Arms**, budget 50 verdicts per query:
  - **cascade:** yes/no verdicts on LUAR-CRUD's top 50;
  - **robust:** `feedback.CANDIDATE_B` (CSLS k 10 w 0.5, shrink 4, Style 0.05, 5 rounds of 10), in LUAR-CRUD space.
  - The frozen loop is not run (run 3 showed robust beats it; dropping it saves cost).
- **Verifier:** Sonnet 5.5, effort medium, the frozen prompt (`verifier.PROMPT`), through Prime Intellect's gateway (`--backend prime`). Verdicts cached by runs 2 and 3 (same model, prompt and text cut) are reused, so a document already judged for a query is not judged again; only new documents are paid for.
- **Comparison:** run 3's LUAR-MUD cascade and robust arms (`runs/writing/qac_live_run3_queries.jsonl`) on the same queries.
- **Primary analysis:** robust (CRUD) - robust (MUD), nDCG@10 at budget 50, paired bootstrap (10,000) over the completed queries.
- **Secondary:** cascade CRUD - MUD; robust - cascade within each space; gold found, R@100, verifier error rates per arm.
- **Predictions** (from the synthetic set): LUAR-CRUD alone and its cascade score below LUAR-MUD's; robust CRUD is below robust MUD (synthetic gap -0.05); robust - cascade is similar or slightly larger in CRUD space than in MUD space (+0.227 on real queries in run 3).
- **Cost:** estimated $46.19 for all 512 (3,190 new calls; uncached verdicts simulated through the real verifier code, priced at run 3's measured Prime rate; 48,092 cached verdicts available). **Cap: $60**, approved 2026-12-01.
- **Stopping rule:** stop when all 512 are done or new spend reaches the $60 cap. No query starts unless the budget can finish it.
- **Integrity checks:** completed set equals the order prefix; each arm judged 50 unique, non-excluded documents per query; every verdict comes from the caches.
- **Command:** `OBLIQ_TASK=writing python qac_live.py crud --final --backend prime --max-usd 60`. Log: `results/run4_luarcrud_final.txt`. Checkpoints: `runs/writing/qac_live_run4_queries.jsonl`, `runs/writing/qac_live_run4.jsonl`.

config: {"rep": "luar_crud", "robust": {"alpha": 1.0, "beta": 2.0, "gamma": 1.0, "shrink": 4.0, "hub_k": 10, "hub_w": 0.5, "style_w": 0.05, "schedule": [10, 10, 10, 10, 10]}, "cascade": {"method": "cascade", "hp": {"alpha": null}, "schedule": [25, 25]}, "budget": 50, "model": "anthropic/claude-sonnet-5.5", "effort": "medium", "backend": "prime"}

## Outcome (2026-12-01): all 512 queries done, $46.25 of the $60 cap (3,191 new calls)

| Budget 50, all 512 real queries, nDCG@10 / gold found / R@100 | LUAR-CRUD | LUAR-MUD (run 3) |
|---|---|---|
| Embedding alone (nDCG@10) | 0.184 | 0.207 |
| Cascade | 0.347 / 0.269 / 0.359 | 0.382 / 0.298 / 0.388 |
| **Robust Rocchio** | **0.555** / 0.534 / 0.616 | **0.609** / 0.596 / 0.678 |

- **Primary, robust CRUD - robust MUD:** **-0.054 [-0.073, -0.037]** (paired bootstrap, 10k); CRUD better on 141 queries, worse on 289.
- **Secondary:** cascade CRUD - MUD -0.035 [-0.053, -0.018]. Robust - cascade: CRUD +0.208 [+0.187, +0.229], MUD +0.227 [+0.207, +0.247].
- **Verifier on CRUD's judgments:** cascade misses 9.4%, false alarms 4.1%; robust misses 11.3%, false alarms 8.1%.
- **Predictions:** CRUD below MUD alone, in the cascade and in robust: confirmed (synthetic gap -0.05, real -0.054). Robust - cascade similar or larger in CRUD space: not confirmed; it is similar but slightly smaller (+0.208 vs +0.227, CIs overlap).
- **Integrity:** completed set is the order prefix (all 512); each arm judged 50 unique documents on every query.
