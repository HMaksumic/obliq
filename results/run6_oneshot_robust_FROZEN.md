# Frozen: run 6, one-shot with robust Rocchio's fixes, real Writing-Style queries

Recorded 2026-12-08, before any real query is judged by this arm. **Status: complete** (outcome at the end). Requested by the user: a fair
one-shot baseline that has every robust Rocchio change except the feedback itself, judged through Prime.

- **Why:** run 3's one-shot baseline (the cascade) judges LUAR-MUD's top 50 in two calls of 25. Robust Rocchio also
  differs from it in representation (Style-Embedding fused at 0.05), the CSLS hubness correction and batching (5 x 10),
  so robust - cascade (+0.227) mixes those changes with the feedback. This arm keeps everything but the feedback.
- **Arm:** `qac_live.ONESHOT_B` = `feedback.CANDIDATE_B` with beta 0 and gamma 0, run through `feedback.RobustRocchio`:
  same space, same hubness term (k 10, w 0.5), same five verifier calls of 10, same final ranking rule (positives,
  unjudged, negatives, each by score). The query vector never moves, so the 50 judged docs are the top 50 of the
  static hub-corrected score. Shrink only scales beta and so has no effect. No parameter is tuned: nothing here
  was chosen on real data, and the arm adds no free parameter to CANDIDATE_B.
- **Queries:** all 512 real queries, in run 2's fixed order, up to 8 at a time; the completed set is a prefix.
- **Verifier:** Sonnet 5.5, effort medium, the frozen prompt (`verifier.PROMPT`), 3,000-character cut, through Prime
  (`--backend prime`). Verdicts cached by runs 2-5 (125,487) are reused, so a doc already judged for a query is not
  judged again; robust Rocchio's first 10 picks are identical by construction, so at least those are cached.
- **Comparison:** paired with run 3's arms on the same 512 queries: robust - one-shot (primary), one-shot - cascade,
  plain Rocchio (loop) - one-shot. nDCG@10 (primary), gold found, R@100 at budget 50. CIs resample the 55 authors
  (10,000 times); per-query bootstrap also reported.
- **Prediction:** one-shot (robust space) a little above the cascade (0.382), far below robust Rocchio (0.609):
  the hubness and style changes were chosen to help the feedback, not the first stage.
- **Cost:** estimated with simulated verdicts through the real code (`qac_live.py oneshot --final --estimate`):
  1,166 new calls, $7.03 for 512 queries. **Cap: $10.**
- **Integrity checks:** completed set is the order prefix; 50 unique, non-excluded docs judged per query; the first
  10 judged docs equal run 3's robust arm's first 10 for every query.
- **Command:** `OBLIQ_TASK=writing python qac_live.py oneshot --final --backend prime --max-usd 10`. Log:
  `results/run6_oneshot_final.txt`. Checkpoints: `runs/writing/qac_live_run6.jsonl`, `..._queries.jsonl`.

config: {"oneshot": {"alpha": 1.0, "beta": 0.0, "gamma": 0.0, "shrink": 4.0, "hub_k": 10, "hub_w": 0.5, "style_w": 0.05, "schedule": [10, 10, 10, 10, 10]}, "budget": 50, "model": "anthropic/claude-sonnet-5.5", "effort": "medium", "backend": "prime", "cap_usd": 10}

## Outcome (2026-12-08): all 512 queries done, $7.07 new for 1,166 Prime calls (cap $10)

| Budget 50, 512 real queries; 95% CIs over the 55 authors | nDCG@10 | Gold found | R@100 |
|---|---|---|---|
| LUAR alone | 0.207 | | 0.376 |
| One-shot, LUAR top 50 (run 3 cascade) | 0.382 [0.342, 0.422] | 0.298 | 0.388 |
| **One-shot, robust space (run 6)** | **0.529** [0.486, 0.571] | 0.477 | 0.577 |
| Plain Rocchio, 25 + 25 (run 3 loop) | 0.562 [0.504, 0.617] | 0.516 | 0.617 |
| Robust Rocchio (run 3) | **0.609** [0.552, 0.663] | 0.596 | 0.678 |

- **Robust - one-shot (robust space): +0.080**, authors [+0.059, +0.101], queries [+0.066, +0.094]; better on 312 queries, worse on 93. This is the feedback's own gain, with representation, hubness and batching held fixed.
- **One-shot (robust space) - cascade: +0.147** [+0.127, +0.168]; so of robust - cascade (+0.227), about two thirds is the first stage, one third the feedback.
- Plain Rocchio (25 + 25, raw LUAR) - one-shot (robust space): +0.032 [+0.008, +0.055].
- **Where the one-shot gain comes from** (first stage alone, no verifier, nDCG@10 / R@100): raw LUAR 0.207 / 0.376; centered LUAR 0.263 / 0.519; + Style-Embedding 0.05 0.281 / 0.540; + CSLS 0.306 / 0.582. Centering, which the cascade (`alpha None`) never had, is the largest single step.
- **With filler removed** (only the 513 query and gold snippets ranked, as in `artifact_audit.py`; replayed from the cached verdicts, identical to the saved rankings): one-shot 0.554 [0.513, 0.595], robust - one-shot **+0.081** [+0.061, +0.100]. The feedback's gain is authorship, not filler separation.
- **Adopted as the baseline** (2026-12-08): `feedback.ONESHOT_B` / `qac_live.ONESHOT` is the One-shot baseline for new runs and in the README; the raw-LUAR cascade stays in the code only so runs 2-4, AuthBench and CrossNews replay.
- **Verifier** on the one-shot's judgments: misses 11.4% of gold, false alarms 5.8%, precision 58.1%.
- **Prediction** (a little above the cascade, far below robust): **not confirmed** for the first half; it is well above the cascade (+0.147). Far below robust: confirmed (-0.080).
- **Integrity:** completed set is the order prefix (all 512); 50 unique, non-excluded docs judged per query; the first 10 judged docs equal run 3's robust arm's for every query.
- Log: `results/run6_oneshot_final.txt`.
