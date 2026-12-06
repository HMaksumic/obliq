# Verifier feedback loop: design choices

2026-11-23 · Writing-Style task · covers the frozen loop (run 2) and robust Rocchio (run 3)

This page collects the design decisions behind the verifier feedback loop in one place. For each one it gives what was chosen, where it lives in the code, why, and what evidence supports it. Results and protocols are recorded in full elsewhere (see [Related records](#related-records)); this page only cites them.

## The loop in brief

For each query:

1. Score every document by a dot product with the query vector (LUAR-MUD space, brute force over the whole corpus).
2. Take the top unjudged documents (10 or 25, depending on the schedule) and send them to Sonnet in a single call. Sonnet returns a yes/no "same author?" verdict for each one.
3. Rebuild the query vector from the original query plus all verdicts so far (Rocchio), then rescore the corpus.
4. Repeat until 50 documents have been judged.
5. Output the top 100: verified "yes" documents first, then unjudged documents by their final score, then verified "no" documents.

```
query ─► score corpus ─► top-b unjudged ─► Sonnet (one call, yes/no each) ─► Rocchio update ─┐
              ▲                                                                              │
              └──────────────────────────── rescore ◄────────────────────────────────────────┘
                                         (until 50 judged)  ─► final top-100 ranking
```

## Summary of choices

| Decision | Frozen loop (run 2) | Robust Rocchio (run 3) | Section |
|---|---|---|---|
| Verifier budget | 50 docs per query | 50 docs per query | [1](#1-budget-50-judgments-per-query) |
| Rounds | 2 × 25 | 5 × 10 | [2](#2-round-schedule) |
| Which docs get judged | top unjudged by current score | same | [3](#3-choosing-what-to-judge) |
| Update rule | Rocchio, β 2, γ 1 | Rocchio, β 2 × n/(n+4), γ 1 | [4](#4-update-rule-rocchio) |
| Representation | LUAR-MUD, centered | LUAR-MUD centered + Style-Embedding at weight 0.05 | [5](#5-scoring-space) |
| Hubness correction | none | CSLS, k 10, weight 0.5 | [5](#5-scoring-space) |
| Separate reranker | none | none | [6](#6-no-separate-reranker) |
| Verifier | Sonnet 5.5, yes/no, one call per round | same | [7](#7-the-verifier) |
| Final ranking | yes → unjudged → no | same | [8](#8-final-ranking) |

Code: the lab version is `run_query` in [src/rocchio_lab.py](../src/rocchio_lab.py), and the live version is `RobustRocchio` in [src/feedback.py](../src/feedback.py) and `qac_sim.Run` in [src/qac_sim.py](../src/qac_sim.py). The live driver is `process` in [src/qac_live.py](../src/qac_live.py), and the verifier is in [src/verifier.py](../src/verifier.py).

## 1. Budget: 50 judgments per query

- **Choice:** every arm (cascade, frozen loop, robust) gets exactly 50 verifier judgments per query. The `Oracle` in `qac_live.py` asserts this, and also that no document is asked about twice and that no banned document is asked about.
- **Why:** to match the repo's frozen system, which is one listwise Sonnet call on LUAR's top 50. Holding the budget fixed means any difference between arms comes from *which* documents get judged, not from how many.
- **Cost:** about $0.086 per query for one method alone (run 2), against $0.077 for the single listwise call. Run 3 ran all three arms for $0.135 per query, because a document is judged only once per query and its verdict is shared by every arm.
- **Not explored live:** other budgets. `rocchio_lab.py budget` describes 25–100 in simulation only.

## 2. Round schedule

- **Choice:** the frozen loop uses 2 rounds of 25. Robust Rocchio uses 5 rounds of 10.
- **Why rounds at all:** feedback can only help if the query vector moves *before* the budget runs out. The cascade (zero updates) is the baseline.
- **Why 25 originally:** it is half of the 50-document budget, which gives one update between the two calls.
- **Why 10 in robust:** it was selected, not derived. The sweep's `schedule` family tried 2×25, 10+40, 15+35, 35+15, 10+15+25, 10+20+20, 5×10, 5+5+10+10+20 and 5+10+15+20 on 900 synthetic queries. Smaller rounds update the vector more often, so later judgments go to better-aimed candidates, at the same total cost.
- **How much it matters:** little. On its own, 5×10 added +0.007 nDCG@10 in selection. A post-hoc estimate on the real queries put robust Rocchio with 2×25 at 0.602, against 0.609 with 5×10. Most of robust Rocchio's gain comes from CSLS and shrinkage (section 5).

## 3. Choosing what to judge

- **Choice:** each round picks the top-*b* documents by current score that have not been judged and are not banned (`qac_sim.top_unseen`, and lines 293–296 of `rocchio_lab.py`).
- **Kept across rounds:** every judged document is blocked from later picks, and its verdict is kept. Nothing is re-asked or discarded.
- **Banned:** the query's own document(s), meaning the benchmark's excluded ids. They are never judged and never ranked.
- **Rejected alternative:** Thompson-sampling exploration on a per-query logistic model. It matched Rocchio in simulation but never beat it (`docs/verifier_feedback.md`).

## 4. Update rule: Rocchio

- **Choice:** after each round, w = q + β · mean(yes) − γ · mean(no). The update starts from the original query `q` every time and uses *all* verdicts so far. It is not applied on top of the previous round's vector.
- **Frozen values:** β 2, γ 1.
- **Robust addition (shrinkage):** β is scaled by n/(n+4), where n is the number of "yes" verdicts. One or two verdicts, which may be wrong, therefore cannot swing the vector far.
- **Why Rocchio:** rescoring is one dot product per document, so it is cheap, and the verifier stays the only expensive step. A learned per-query classifier (logistic regression on query, verdicts and unlabeled documents) matched Rocchio but never beat it. With 4–6 confirmed positives per query it reduces to roughly the same update.
- **Rejected in selection** (900 synthetic queries, all of them scored below the frozen loop): weighting positives by leave-one-out consistency, ordering positives by consistency, hard negatives only, pseudo-relevance feedback from unjudged top documents, and z-norm hubness.

## 5. Scoring space

- **LUAR-MUD:** the repo's authorship encoder and first stage. Each snippet is one episode of up to 512 tokens, L2-normalized. The loop centers it (whitening shrinkage α = 1, i.e. centering only). The cascade uses the raw normalized vectors, so the documents it judges are exactly LUAR's top 50.
- **Style-Embedding (robust only):** centered and appended with weight 0.05, so a dot product is (cos_LUAR + 0.05 · cos_Style) / 1.05. It is a small added signal from a second style model.
- **CSLS hubness correction (robust only):** each score has 0.5 × (the document's mean cosine to its 10 nearest documents) subtracted. Posts that look like everyone's stop using up judgments and stop attracting false "yes" verdicts. This was the largest single gain in selection, +0.021 to +0.022.
- **Search:** exact brute-force dot products over about 10k documents each round. There is no ANN index, and none is needed at this corpus size.
- **Known artifact:** on the real benchmark, filler documents are more "hubby" than gold, so CSLS partly benefits from a property unrelated to authorship. `results/artifact_audit.md` finds that robust − loop is still +0.050 [+0.032, +0.070] with filler removed, so the gain comes from authorship.

## 6. No separate reranker

There is no cross-encoder or learned reranker. The only ranking function is the dot product with the current Rocchio vector, minus the hubness term. The verifier returns binary verdicts and never orders documents. Its verdicts affect the output in two ways only: they move the query vector, and they put confirmed documents at the top of the final ranking (section 8).

## 7. The verifier

- **Model:** Sonnet 5.5 at effort medium, with structured JSON output (`{id, same_author}` per candidate). Each passage is whitespace-normalized and cut to 3,000 characters. There is deliberately no refusal fallback to another model, because a fallback would silently change the verifier.
- **Prompt:** the first two paragraphs are the repo's aligned listwise prompt (`writing_big.ALIGNED`), copied word for word: judge style, not topic. Only the task changes, from ranking to yes/no. The prompt also says "Any number of the candidates, including none or all, may be by the query's author", so the model does not feel obliged to accept some.
- **Batching:** one call per round. Every candidate in the round is sent together and judged in that one reply, so a call holds up to 25 candidates (frozen) or up to 10 (robust).
  - *Why (stated in the code):* to match the frozen listwise system, which makes one Sonnet call on the top 50, and to reuse its prompt so that only the task changes.
  - *Why (inferred, not documented):* cost and latency. The query passage is sent once per call instead of once per candidate. A call of 25 posts uses about 20,000 input tokens and about 300 output tokens.
- **Candidate order:** shuffled with a seed derived from the query and the candidate set, so a candidate's position does not reveal its first-stage rank.
- **Caching and sharing:** verdicts are cached per (query, document) and shared across arms and across runs. Run 3 reused run 2's verdicts on its first 144 queries. A call sends only the candidates that are not yet cached.
- **Measured error rates (run 3, real queries):** misses 10.6% / 12.4% / 11.8% of gold; false alarms 3.0% / 5.0% / 7.0%; precision 61.8% / 64.5% / 60.7% (cascade / loop / robust).
- **Main failure mode:** confusing one author with another. Once Sonnet wrongly accepted one post by another author, it accepted another post by that same author 70% of the time, against a 4.2% base rate (pilot, tune split). Rocchio amplifies this, because a false "yes" pulls the vector toward that author's other posts. Shrinkage and CSLS both target this failure.

## 8. Final ranking

- **Order:** (1) verified "yes" documents, sorted by final score; (2) unjudged documents, sorted by final score, which includes the last round's update; (3) verified "no" documents; banned documents dropped; cut at 100.
- **Lab vs live:** the lab leaves out the verified "no" documents instead of putting them last. With about 10k unjudged documents the two give the same top 100 (checked in `tests/test_pipeline.py`).
- **Consequence:** whenever 10 or more documents are accepted, the top 10 consists only of verified "yes" documents. nDCG@10 then depends mainly on verifier precision and hardly at all on the scores. This is why false alarms matter more than misses.
- **Scoring:** nDCG@10 (primary) and R@100 against gold, and the share of gold judged within the budget.

## 9. How the choices were selected

- **Synthetic only:** every robust-Rocchio choice was made in `rocchio_lab.py`, which refuses to run on a non-synthetic task.
- **Simulated verifier:** a noise model fitted to the pilot's 1,000 tune-split verdicts. Each wrong author is "confused" with the query's author with probability 0.029, and a confused author's posts are accepted at 0.886, other posts at 0.013. Gold is missed at 0.105. Choices were checked under uniform noise and a similarity-dependent variant as well.
- **Selection set:** 900 synthetic queries (the 100 tune-split queries plus 800 built the same way), with authors disjoint from the eval split.
- **Held-out check:** the 100 eval-split queries, scored once. Robust − frozen loop was +0.034 to +0.046 under the three noise models and +0.036 [+0.011, +0.062] with live verdicts where cached.
- **Real test (run 3, 512 queries, plan frozen beforehand):**

| Budget 50 | nDCG@10 | Gold found | R@100 |
|---|---|---|---|
| LUAR alone | 0.207 | | |
| Cascade | 0.382 | 0.298 | 0.388 |
| Frozen loop | 0.562 | 0.516 | 0.617 |
| Robust Rocchio | 0.609 | 0.596 | 0.678 |

Robust − loop: +0.047 [+0.034, +0.062] by query, and +0.047 [+0.029, +0.068] when resampling the 55 authors.

## Open questions and caveats

- **Batch context effects are not modelled.** The simulator draws each verdict independently given the document's author, using rates fitted on 25-candidate calls. If Sonnet's errors depend on how many candidates share a call, or on which ones (for example, two posts by the same wrong author in one batch), the lab could not see it. That includes the 25 → 10 change. A free check is possible: the pilot cache records each call's documents, so error rates can be compared by batch size and by how many posts per wrong author shared a call.
- **Real batch sizes vary.** Arms run one after another, and cached documents are not sent again. A later arm's round of 10 or 25 may therefore send only a few new documents. One arm's verdicts come from calls of mixed sizes and mixed company, and run 3 also reuses run 2's 25-candidate calls.
- **Backend change.** Sonnet missed 6.2% of gold through OpenRouter (first 144 queries) and 12.4% through Prime (the other 368), with equal false alarms. Paired comparisons share a backend within each part, but the absolute scores mix the two.
- **Clustered queries.** The 512 queries come from only 55 authors, so per-query confidence intervals are too narrow. Use the author-resampled ones.
- **CSLS and the filler artifact** are addressed by the artifact audit (section 5). A paid ablation run without CSLS has not been done.

## Related records

- [docs/verifier_feedback.md](verifier_feedback.md): the original write-up of the loop (run 2) and the classifier comparison
- [results/rocchio_lab.md](../results/rocchio_lab.md): robust-Rocchio selection record
- [results/qac_live_writing_FROZEN.md](../results/qac_live_writing_FROZEN.md): frozen loop config (run 2)
- [results/run3_robust_FROZEN.md](../results/run3_robust_FROZEN.md): run-3 plan, outcome and validity checks
- [results/artifact_audit.md](../results/artifact_audit.md): authorship vs filler separation
- [results/rocchio_lab_noise.json](../results/rocchio_lab_noise.json): fitted noise model
- [docs/report/robust_rocchio.tex](report/robust_rocchio.tex): report draft
