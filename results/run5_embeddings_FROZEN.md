# Frozen: run 5, robust Rocchio with StyleDistance, Style-Embedding and Qwen3-Embedding-0.6B, real Writing-Style queries

Recorded 2026-12-05, before any real query is judged in these spaces. **Status: complete** (outcome at the end). Requested by the user: run the three embeddings
on the robust Rocchio arm only, comparable to LUAR-MUD (run 3) and LUAR-CRUD (run 4).

- **Why:** `results/rocchio_by_embedding_writing.png` has live Sonnet results only for LUAR-MUD and LUAR-CRUD; the
  other three spaces are simulated (Sonnet's Writing rates). This run replaces those simulations with the live system.
- **Queries:** all 512 real queries, in run 2's fixed order (`np.random.default_rng(0).permutation(sorted query ids)`),
  up to 8 at a time. The completed set is a prefix of that order.
- **Representations** (existing embeddings in `runs/writing/`, from `embed.py`, one 512-token snippet each,
  L2-normalized): `styledistance` (StyleDistance/styledistance, revision b7df5f0b), `style`
  (AnnaWegmann/Style-Embedding), `qwen3` (Qwen/Qwen3-Embedding-0.6B, symmetric, no instruction).
- **Arm:** robust Rocchio only, `feedback.CANDIDATE_B` unchanged (CSLS k 10 w 0.5, shrink 4, Style-Embedding fused
  at 0.05, 5 rounds of 10), budget 50, exactly as in runs 3 and 4; only the first-stage space changes. For the
  `style` run the 0.05 Style-Embedding fusion is the same space added to itself (kept so the system is identical).
  No cascade arm.
- **Verifier:** Sonnet 5.5, effort medium, the frozen prompt (`verifier.PROMPT`), 3,000-character cut, through
  Prime's gateway (`--backend prime`). Verdicts cached by runs 2, 3 and 4 (71,619) are reused, and each run-5 space
  also reuses the verdicts of the run-5 spaces already finished, so a document is never judged twice for a query.
- **Metrics:** nDCG@10 (primary), gold found and R@100 at budget 50; embedding alone; verifier error rates. CIs:
  per-query bootstrap, and author-clustered (55 authors) for the comparison plot.
- **Comparison:** LUAR-MUD robust 0.609 (run 3) and LUAR-CRUD robust 0.555 (run 4), same queries, verifier, budget.
- **Predictions** (simulated, `results/attribute_encoding_writing.txt`, without the 0.05 style fusion):
  StyleDistance about 0.39, Style-Embedding about 0.29, Qwen3 about 0.17; all below both LUAR models.
- **Cost:** estimated with simulated verdicts through the real code (`qac_live.py embed5 --estimate`): StyleDistance
  $37.92, Style-Embedding $39.62, Qwen3 $37.63 (about $115). **Caps: $50 each.** Run in the order StyleDistance,
  Style-Embedding, Qwen3.
- **Integrity checks:** completed set equals the order prefix; 50 unique, non-excluded documents judged per query.
- **Command:** `OBLIQ_TASK=writing python qac_live.py embed5 --rep R --final --backend prime --max-usd 50`. Logs:
  `results/run5_<rep>_final.txt`. Checkpoints: `runs/writing/qac_live_run5_<rep>.jsonl`, `..._queries.jsonl`.

config: {"robust": {"alpha": 1.0, "beta": 2.0, "gamma": 1.0, "shrink": 4.0, "hub_k": 10, "hub_w": 0.5, "style_w": 0.05, "schedule": [10, 10, 10, 10, 10]}, "reps": ["styledistance", "style", "qwen3"], "budget": 50, "model": "anthropic/claude-sonnet-5.5", "effort": "medium", "backend": "prime", "caps_usd": {"styledistance": 50, "style": 50, "qwen3": 50}}

## Outcome (2026-12-05): all 512 queries done in all three spaces, $107.04 new (caps $50 each)

| Robust Rocchio, budget 50, 512 real queries; 95% CIs over the 55 authors | Embedding alone (nDCG@10) | Robust nDCG@10 | Gold found | R@100 | New cost |
|---|---|---|---|---|---|
| LUAR-MUD (run 3, for comparison) | 0.207 [0.177, 0.239] | **0.609** [0.552, 0.663] | 0.596 | 0.678 | – |
| LUAR-CRUD (run 4, for comparison) | 0.184 [0.160, 0.211] | **0.555** [0.498, 0.610] | 0.534 | 0.616 | – |
| StyleDistance | 0.110 [0.088, 0.133] | **0.393** [0.346, 0.440] | 0.333 | 0.458 | $37.82 |
| Style-Embedding | 0.076 [0.057, 0.096] | **0.288** [0.248, 0.330] | 0.228 | 0.331 | $33.61 |
| Qwen3-Embedding-0.6B | 0.042 [0.028, 0.058] | **0.239** [0.207, 0.275] | 0.184 | 0.297 | $35.61 |

- **Verifier (robust arm's judgments):** StyleDistance misses 13.0%, false alarms 5.0%, precision 51.8%; Style-Embedding 14.0% / 4.6% / 43.0%; Qwen3 8.0% / 6.2% / 32.5%.
- **Predictions:** StyleDistance about 0.39: confirmed (0.393). Style-Embedding about 0.29: confirmed (0.288). Qwen3 about 0.17: **not confirmed**, live is higher (0.239). All three below both LUAR models: confirmed.
- **Integrity:** completed sets are the order prefix (all 512); 50 unique, non-excluded documents judged per query in every space.
- Logs: `results/run5_styledistance_final.txt`, `results/run5_style_final.txt`, `results/run5_qwen3_final.txt`.
