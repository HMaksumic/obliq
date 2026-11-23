# Frozen: run 3, robust Rocchio vs the frozen loop and the cascade, real Writing-Style queries

Recorded 2026-11-22, before any real query is judged by the robust arm.

- **Why:** robust Rocchio (`feedback.CANDIDATE_B`) was selected on synthetic data only, without touching any real query, and beat the frozen loop on the held-out synthetic eval split by +0.034 to +0.046 nDCG@10 (+0.036 [+0.011, +0.062] with live verdicts where cached). Selection record: `results/rocchio_lab.md`.
- **Queries:** all 512 real queries (OBLIQ-Bench `analogues/writing`), in run 2's fixed order (`np.random.default_rng(0).permutation(sorted query ids)`), up to 8 at a time. A query counts only if all three arms complete it, so the completed set is always a prefix of that order: a random sample.
- **Arms**, each with a verifier budget of 50 docs per query:
  - **cascade:** yes/no verdicts on LUAR's top 50 (run 2's baseline);
  - **loop:** the frozen run-2 loop (Rocchio, centering, beta 2, gamma 1, 2 rounds of 25), `results/qac_live_writing_FROZEN.md`;
  - **robust:** robust Rocchio: CSLS hubness correction (k 10, weight 0.5), beta shrunk by n / (n + 4), Style-Embedding fused at weight 0.05, 5 rounds of 10.
- **Verifier:** Sonnet 5.5 (`anthropic/claude-sonnet-5.5`), effort medium, the same yes/no prompt (`verifier.PROMPT`), through Prime Intellect's gateway (`--backend prime`). Within a query each document is judged once and the verdict is shared by every arm. Run 2's cached verdicts (its first 144 queries, via OpenRouter) are reused, so on those queries the cascade and loop arms replay run 2 exactly and only the robust arm's additional documents are judged, via Prime.
- **Stopping rule:** stop when all 512 are done or when new spend reaches the cap of **$80** (recorded per-call cost). No query starts unless the budget can finish it.
- **Primary analysis:** robust - loop, nDCG@10 at budget 50, paired bootstrap (10,000 resamples) over the completed queries.
- **Secondary:** loop - cascade and robust - cascade, same test; this also completes run 2 if all 512 finish. Gold found within budget, R@100 and verifier error rates per arm are reported.
- **Integrity checks after the run:** completed set equals the order prefix; each arm judged 50 unique, non-excluded documents per query; on run 2's 144 queries the cascade and loop arms equal run 2's saved records; every verdict comes from the caches.
- **Command:** `OBLIQ_TASK=writing python qac_live.py robust --final --backend prime --max-usd 80` (or `python src/pipeline.py loop robust --final --backend prime --max-usd 80`). Log: `results/run3_robust_final.txt`. Checkpoints: `runs/writing/qac_live_run3_queries.jsonl` and `runs/writing/qac_live_run3.jsonl`.

config: {"robust": {"alpha": 1.0, "beta": 2.0, "gamma": 1.0, "shrink": 4.0, "hub_k": 10, "hub_w": 0.5, "style_w": 0.05, "schedule": [10, 10, 10, 10, 10]}, "loop": {"method": "rocchio", "hp": {"alpha": 1.0, "beta": 2, "gamma": 1}, "schedule": [25, 25]}, "cascade": {"method": "cascade", "hp": {"alpha": null}, "schedule": [25, 25]}, "budget": 50, "model": "anthropic/claude-sonnet-5.5", "effort": "medium", "backend": "prime"}

## Outcome (2026-11-22): all 512 queries done, $69.11 of the $80 cap

| Budget 50, all 512 real queries | nDCG@10 | Gold found | R@100 |
|---|---|---|---|
| LUAR alone | 0.207 | | |
| cascade | 0.382 | 0.298 | 0.388 |
| loop (frozen run 2) | 0.562 | 0.516 | 0.617 |
| **robust** | **0.609** | **0.596** | **0.678** |

- **Primary, robust - loop:** **+0.047 [+0.034, +0.062]** (paired bootstrap, 10k), better on 232 queries, worse on 122.
- **Secondary:** robust - cascade +0.227 [+0.207, +0.247] (403 / 43); loop - cascade +0.179 [+0.161, +0.199] (351 / 64). This completes run 2 on all 512.
- **By part:** run 2's first 144: cascade 0.408, loop 0.607, robust 0.657 (+0.050 [+0.024, +0.080]); the other 368: cascade 0.372, loop 0.544, robust 0.590 (+0.046 [+0.031, +0.063]).
- **Verifier error rates:** misses 10.6% / 12.4% / 11.8% of gold; false alarms 3.0% / 5.0% / 7.0%; precision 61.8% / 64.5% / 60.7% (cascade / loop / robust).
- **Cost:** $69.11 for 3,417 new calls through Prime, $0.135/query over all three arms.
- **Integrity checks, all passed:** all 512 completed; every arm judged 50 unique, non-excluded docs per query; the cascade judged exactly LUAR's top 50; on run 2's 144 queries the cascade and loop arms equal run 2's saved records; all 76,800 arm verdicts match the caches, with no doc judged twice; nDCG recomputed from the saved rankings matches. One numpy matmul warning appeared in the log (around query 300); an offline replay of the loop arm on all 512 found no non-finite scores and identical rankings.
- Full log: `results/run3_robust_final.txt`.

## Validity checks (2026-11-22, after the run)

- **No label leakage.** The methods receive only the query id, its row and the benchmark's excluded ids (`qac_live.process`); gold appears nowhere in `feedback.py`, `qac_sim.Run` or the oracle, and the verifier sees only query and candidate texts. Falsification: with an uninformative verifier ("no" to everything, or "yes" at random with probability 0.06 or 0.2), all three arms collapse to 0.02-0.11 nDCG@10 on the 512 queries, below even their first stages. All of the 0.6 comes from Sonnet's verdicts.
- **No real data in selection.** Robust Rocchio was chosen in `rocchio_lab.py`, which refuses non-synthetic tasks; the only live verdicts it used are the pilot's tune-split ones (fit) and the synthetic eval run's (scoring once). Real queries have now been scored by run 1 (listwise), run 2 (cascade, loop) and run 3; every scoring is reported.
- **Clustered queries.** The 512 queries come from 55 authors (6-20 queries each; nearly every snippet of a query author is also a query), so per-query CIs are too narrow. Resampling authors: robust - loop +0.047 [+0.029, +0.068], better for 40 of 55 authors, worse for 13; robust - cascade +0.227 [+0.195, +0.258]; loop - cascade +0.179 [+0.151, +0.208].
- **Benchmark artifact that CSLS partly exploits.** Only 513 documents are query or gold snippets; the other 9,876 are filler that contains near-duplicate clusters (13.4% have a neighbour above cosine 0.9, against 0% of query-author snippets) and is shorter (median 1,984 vs 2,899 characters). Gold snippets are therefore less "hubby" than average (mean 10-NN cosine 0.561 vs 0.664; equal on the synthetic set), and the CSLS term favours them for a reason unrelated to authorship. CSLS was selected on synthetic data, which has no such artifact. Estimated with live verdicts where cached and gold-simulated ones otherwise (89% live), robust without CSLS scores about 0.597 (without style 0.594, without shrink 0.607, with 2 rounds of 25 0.602), so robust - loop would remain about +0.035 even if all of CSLS's effect were the artifact. A paid ablation run would replace this estimate.
- **Backend change.** On cascade candidates Sonnet missed 6.2% of gold through OpenRouter (first 144) and 12.4% through Prime (other 368), with equal false alarms. Within each part all arms share one backend, and robust - loop is similar in both (+0.050 and +0.046); the absolute scores mix the two.
- **Not excluded:** pretraining exposure of LUAR-MUD or Sonnet to the benchmark's texts, which would affect every system's absolute score (including OBLIQ-IR, distilled from LUAR) but not the paired comparisons; and context effects from sharing one verdict per (query, doc) across arms, whose batches differ.
- **Authorship vs filler separation:** audited in `results/artifact_audit.md` (evaluation only, no API calls). Robust - loop is +0.050 [+0.032, +0.070] with filler removed, so robust's gain is authorship and the CSLS estimate above was too pessimistic. The loop's gain over the cascade is partly separation: a cascade given perfect filler removal scores 0.532-0.575.

## Provenance: what was known when robust Rocchio was chosen (added 2026-11-22, after the run)

- **Known beforehand:** only run 2's aggregate results on its first 144 queries. Those were cascade 0.408, loop 0.607 and the verifier error rates, all in `docs/verifier_feedback.md` as committed in `58e902a` before this work began. The same aggregates were re-printed by `qac_live.py final --report-only` and by the replay tests while refactoring.
- **Not examined before run 3:** no per-query real results, real verdicts or real gold. The other real-data reads before run 3 were LUAR's aggregate first stage (0.207 / 0.376) and Style-Embedding vectors for the corpus, which carry no labels.
- **Every robust-Rocchio choice was made in `src/rocchio_lab.py`, which refuses to import on a non-synthetic task:**
  - the noise model, fitted to the pilot's synthetic tune verdicts;
  - the 900-query synthetic selection set;
  - the eight tweak families, written into the lab before its first sweep;
  - the grids and the plateau choice;
  - A vs B, both scored once on the synthetic eval split.
- **Re-running the deciding configurations reproduces the saved selection numbers exactly** (900 synthetic queries, confusion noise, 3 seeds): A 0.5285, B 0.5308, frozen loop 0.4943.
- **Timeline** (file creation times, 2026-11-22):
  - 16:50-17:43: noise fit, sweep and grids;
  - 17:43: held-out synthetic eval;
  - 17:54: `feedback.CANDIDATE_B` fixed;
  - 17:58: `results/rocchio_lab.md`;
  - 20:47:01: this plan;
  - 20:47:16: first real verdict.
- **Overfitting check:** robust - loop is +0.046 [+0.028, +0.066] on the 368 queries run 2 never scored and +0.050 [+0.020, +0.085] on the 144 it did (author-clustered). Fitting to the 144 would show a larger gain there.
- **Limits of this evidence:** nothing was committed or hashed before the run, so the timestamps are not tamper-proof; and run 1 (listwise) had scored all 512 queries in an earlier session (aggregate 0.360 only). Future frozen runs should commit the config and record its hash in the plan before the first API call.
