# Pre-registered prediction: Congress

Written 2026-11-01, after the representation-sufficiency measurement and the BM25/dense baselines on the
hardened synthetic set (data/congress_synth2: BM25 .014, dense .023 nDCG@10; real: .004 / .002), and
BEFORE running any query translation, index-time enrichment or LLM verifier on Congress (synthetic or real).

## Measurement

| task | AUC full | AUC repr | S |
|---|---|---|---|
| Math | .886 | .864 | .975 |
| Twitter | .886 | .787 | .888 |
| Writing-Style | .894 | .552 | .617 |
| Congress (repr = Haiku description of the exchange in each passage; the post is already a description) | 1.000 | .997 | .997 |

Caveat stated in advance: on Congress the judge is perfect on full texts because the hard negative (the top
dense-ranked non-gold passage) is not hard when dense recall is this low, so S is near its ceiling and is
weaker evidence than on the other tasks.

## Predictions (synthetic set data/congress_synth2; checked before any real-query run)

1. Index-time enrichment carries real gain here, as on Math: retrieving by the post against index-time
   descriptions of each passage's exchange (dynamic, register, rhetorical moves) beats retrieving against the
   passage text, and fusing it with text retrieval raises recall@100 by at least 50% relative.
2. Translating the index into the query's space beats translating the query into the index's space:
   description-based retrieval beats a transcript-style rewrite of the query (HyDE into transcript
   language, the direction of the paper's GPT-5.2 query rewriter) on recall@100.
3. Verifier alignment holds: a listwise reranker told that the post deliberately misremembers one or two
   details beats a generic relevance reranker on the same top-K.

A prediction counts as failed if the synthetic results contradict it; failures will be reported.

## Outcomes (synthetic, 2026-11-02; descriptions = Qwen3-8B, local, whole corpus)

| first stage | nDCG@10 | R@10 | R@100 | R@1000 |
|---|---|---|---|---|
| base (BM25 + dense on passage text) | .033 | .047 | .108 | .316 |
| desc (post vs descriptions, query instruction) | .014 | .028 | .066 | .259 |
| descsym (no instruction) | .013 | .024 | .075 | .236 |
| text+desc (RRF) | .044 | .061 | .127 | .392 |
| HyDE, Qwen3-8B transcript rewrite | .134 | .203 | .349 | .585 |
| HyDE, Sonnet transcript rewrite | .508 | .642 | .797 | .901 |
| hyde+desc | .485 | .642 | .807 | .906 |

1. **FAILED.** Description retrieval is worse than text retrieval (R@100 .066 vs .108), and fusion raises
   R@100 by 18% relative (.108 -> .127), not >= 50%.
2. **FAILED.** Query-side translation wins by a wide margin: even the local Qwen rewrite (R@100 .349) is
   5x description retrieval (.066). The Sonnet rewrite is higher still but is likely inflated by
   self-inversion (the synthetic posts were written and hardened by Sonnet), so the Qwen number is the
   honest comparison.

Diagnosis: the descriptions describe what every hearing exchange shares. The most common openings ("A member of
Congress presses a", "A senior official from the Department") cover thousands of passages each, and nearly
all say "presses / deflects / tense". The prompt removed names, committees and quotes, and with them the
topical content that tells passages apart. The posts stay distinctive through their topical gist, which
HyDE recovers. S = .997 did not warn of this, because S is a pairwise test against one easy negative and
does not measure whether a representation separates a passage from 213k near-identical ones.
Lesson for the paper: representation sufficiency must be measured against a hard pool, or at retrieval
scale. The attribute to extract must be the one that is *discriminative* in the corpus, not merely
the one the query talks about.

3. **NOT SUPPORTED (untestable at ceiling).** First stage = Sonnet HyDE, Sonnet listwise rerank of the top 50
   (batch): aligned .754 nDCG@10 (R@10 .759), generic .754 (R@10 .764). Both rerankers place nearly
   every gold passage that is in the top 50 into the top 10 (R@100 = .797), so this synthetic set cannot
   separate them. The likely reason is that the hardening pass stripped the specifics, so the synthetic
   posts contain few concrete wrong details for a generic reranker to trip on.

Frozen for the real run (chosen before it): first stage = Sonnet HyDE; Sonnet aligned listwise rerank of the
top 50 (aligned kept as the pre-planned prompt; no synthetic evidence favours either).
