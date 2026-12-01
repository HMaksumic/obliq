# Embedding ablation: does the feedback loop need an authorship encoder?

2026-11-23. Evaluation only: no API calls, nothing tuned, frozen configurations. Every arm runs in LUAR-MUD space and again in Qwen3-Embedding-0.6B space (general-purpose topical embedder, `embed.py qwen3`, symmetric, 512-token cap) with identical verifier draws, so LUAR - Qwen3 is paired. Code: `src/embedding_ablation.py`; full output: `results/embedding_ablation_real.txt`, `results/embedding_ablation_synth.txt`.

**Real-query scoring note.** This scores the 512 real queries with simulated and cached verdicts (no selection), like `artifact_audit.md`.

**Checks.** On real queries, the LUAR arms replayed from cached Sonnet verdicts reproduce run 3 exactly (cascade 0.382, loop 0.562, robust 0.609). On the synthetic selection set, they reproduce `rocchio_lab.md` (frozen loop 0.493 vs 0.494, candidate B 0.531 vs 0.530). Qwen3 alone scores 0.042 on real queries, against 0.044 in `baselines.py`, which used the query prompt and no length cap.

## Results (nDCG@10)

Real queries, verifier "hybrid" (cached Sonnet verdicts where they exist, else draws at Sonnet's measured yes-rates: gold 0.873, wrong-author non-filler 0.060, filler 0.030). Robust Rocchio is run without Style-Embedding in both spaces. CIs resample the 55 authors.

| Arm | LUAR | Qwen3 | LUAR - Qwen3 |
|---|---|---|---|
| First stage alone | 0.207 | 0.042 | +0.165 [+0.132, +0.200] |
| Cascade (verify top 50) | 0.382 | 0.116 | +0.266 [+0.225, +0.309] |
| Frozen loop | 0.562 | 0.143 | +0.418 [+0.352, +0.484] |
| Robust Rocchio (no Style) | 0.598 | 0.182 | +0.416 [+0.351, +0.481] |
| Loop - first stage | +0.355 | +0.101 | Qwen3 keeps 28% |
| Loop - cascade (what feedback adds) | +0.179 | +0.027 | Qwen3 keeps 15% |

Synthetic selection set (900 queries, fitted confusion noise, no filler artifact):

| Arm | LUAR | Qwen3 |
|---|---|---|
| First stage alone | 0.263 | 0.031 |
| Cascade | 0.417 | 0.086 |
| Frozen loop | 0.493 | 0.103 |
| Robust Rocchio (no Style) | 0.525 | 0.111 |
| Loop - cascade | +0.077 | +0.017 |

## Findings

- **Most of the gain needs LUAR.** With Qwen3, the full robust loop and 50 Sonnet verdicts score 0.182, below LUAR alone with no LLM (0.207). The loop keeps 28% of its gain over the first stage and 15% of its gain over the cascade.
- **Why:** Rocchio only helps if an author's other posts sit near the confirmed ones. In Qwen3 space they don't. Its 50 judgments find 10% of gold (LUAR: 52%), and 83% of what it judges is filler (LUAR: 41%).
- **The loop's filler separation lives in LUAR space too.** With Qwen3, the loop barely leaves the filler (41.6 of 50 judged docs are filler, against 43.9 for its cascade), and its small gain shrinks from +0.031 to +0.017 with filler removed (sim verifier). With LUAR, +0.161 of +0.202 survives filler removal. A topical embedding gives the loop no separation shortcut. What separation it gets comes with the authorship space, matching the audit's finding that LUAR neighbour density is a filler feature.
- **The simulated verifier is calibrated for LUAR:** the sim-verifier loop scores 0.572, against 0.562 with real cached verdicts. For Qwen3, only 9-13% of verdicts are cached, so its numbers rest on the simulation.

## Caveats

- The sim verifier draws each verdict independently by doc type. It ignores Sonnet's author-confusion clustering, and any tendency to accept topically similar posts. Qwen3's candidates are topically close to the query, so live Sonnet could be fooled more often on them, which would make Qwen3 look worse still, not better.
- One general-purpose embedder. A different one (e5, Gemini-Embedding: 0.164 in the paper) could keep more of the gain.
