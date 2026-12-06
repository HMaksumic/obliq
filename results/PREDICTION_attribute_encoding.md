# Prediction: Rocchio needs the attribute encoded in the document space

Written 2026-11-25, before `src/attribute_encoding.py` was run.

## Hypothesis

Rocchio feedback helps on an oblique task only if the document embedding encodes that task's latent attribute. Documents that share the attribute must sit near each other. On Writing-Style, Rocchio adds +0.18 over the cascade in LUAR space and +0.03 in Qwen3 space (`results/embedding_ablation.md`). If the hypothesis is right, the same pattern should appear on a second task, Math Meta-Program (x = shared proof strategy), as the space moves from topical to strategy-encoding.

## What is measured

- **Attribute encoding (cohesion):** for each gold-group document g, its other group members are retrieved with g as the query (no query text, no feedback). The score is mean average precision, averaged over the group's documents and then over groups. This measures the geometry Rocchio relies on, and it is computed without running Rocchio. It is also computed over non-filler documents only, so that "encodes the attribute" is kept apart from "separates gold from filler".
- **Feedback gain:** robust Rocchio (no Style-Embedding) minus the cascade, at the same budget of 50 verdicts, in nDCG@10. This is the outcome, not Rocchio's absolute nDCG. A better space also lifts the first stage and the cascade, so absolute nDCG would confound the two.

## Spaces

- **Math:** Qwen3-0.6B on problem text (topical), OBLIQ-IR-3B on problem text, Qwen3 on problem + sketch, OBLIQ-IR on problem + sketch. Also an interpolation from Qwen3-problem to OBLIQ-IR-sketch, and a circular oracle control that appends one-hot group labels.
- **Writing:** Qwen3, Style-Embedding and LUAR.

## Verifiers

- **perfect**
- **writing-noise:** Sonnet's measured Writing rates (gold 0.873, wrong-group non-filler 0.060, filler 0.030), applied on both tasks so the noise is the same.
- **math-sonnet:** Sonnet's 0-3 grades on Math (`archive/rerank/grade-tax.jsonl`), with grade ≥ 2 counted as yes (gold 0.213, non-filler 0.077, filler 0.067).

## Predictions

1. **Cohesion order on Math:** Qwen3-problem < OBLIQ-problem < Qwen3-sketch < OBLIQ-sketch.
2. **Main:** with the perfect and writing-noise verifiers, the feedback gain rises with cohesion across the Math spaces and along the interpolation. Pooled over Math and Writing, the Spearman correlation between cohesion and feedback gain is at least 0.7.
3. **Topical space:** Qwen3-problem's feedback gain is small, below +0.05 under writing-noise.
4. **Verifier bottleneck:** with math-sonnet, the feedback gain is near zero (|gain| < 0.03) in every real space. A space that encodes the attribute is necessary but not sufficient.
5. **Per query:** within each space, cohesion predicts the feedback gain beyond first-stage nDCG (positive coefficient in a pooled regression with space fixed effects).

**Falsified if** under the perfect verifier OBLIQ-sketch's feedback gain is no larger than Qwen3-problem's, or the pooled correlation is ≤ 0.3.

## Caveats known in advance

- Math has only 33 gold groups, and one of them holds 36 of the 151 queries. CIs resample groups, and group-weighted means are reported too.
- Real Math queries are scored with simulated verdicts and nothing is tuned (as in `embedding_ablation.md`). OBLIQ-IR was trained on synthetic OBLIQ data, not the benchmark queries.
- The sketches are Sonnet-written, so the "strategy" in sketch space is partly Sonnet's reading of the problem.
