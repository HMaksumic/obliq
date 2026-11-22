# Pre-registered prediction: Writing-Style

Written 2026-11-01, after the representation-sufficiency calibration (extractability/results.json) and
after first-stage encoder baselines on the synthetic set (BM25 .055, dense .036, Style-Embedding .055,
LUAR-MUD .271 nDCG@10 on data/writing_synth2), and BEFORE running any LLM enrichment or LLM verifier on
Writing-Style (synthetic or real).

## Measurement

Representation sufficiency S = judge AUC on index-time LLM representations / judge AUC on full texts
(100 positive + hard-negative pairs per synthetic task; Sonnet judge; src/extractability.py):

| task | AUC full | AUC repr | S | observed share of gain from the index side |
|---|---|---|---|---|
| Math | .886 | .864 | .975 | ~86% (index + query sketch .114 -> .213; rerank +.016) |
| Twitter | .886 | .787 | .888 | ~10% (index + example tweets .007 -> .028; verification -> .198) |
| Writing-Style | .894 | .552 | .617 | to be measured |

## Predictions (synthetic set data/writing_synth2; checked before any real-query run)

1. LLM-written style descriptions as index-time enrichment add little: fusing description-based retrieval
   with LUAR-MUD changes nDCG@10 by less than +0.01 (or lowers it).
2. Any gain beyond the LUAR-MUD first stage comes from query-time verification on raw text.
3. Verifier alignment matters here too: a listwise LLM reranker told to judge authorship by style and to
   ignore topic beats a generic relevance reranker on the same LUAR-MUD top-K, and the generic one does not
   beat LUAR-MUD alone.
4. Consequently the index-side share of our gain over the dense baseline is driven by the specialized
   (non-LLM) attribute encoder, not by LLM enrichment.

A prediction counts as failed if the synthetic results contradict it; failures will be reported.

## Outcome on the synthetic set (2026-11-01; runs/writing_synth2/eval_big.txt)

- Prediction 1 (LLM style descriptions add < +0.01): HELD. (First batch failed on API credits; rerun after
  top-up, all 10,200 succeeded, ~$7.65.) Haiku style descriptions alone .015 nDCG@10; LUAR + descriptions
  RRF .131 (-.139 [-.166, -.114], 20/119 wins/losses); z-score sum at weight 0.25 / 0.5: .264 / .247.
- Prediction 2 (gain beyond LUAR comes from query-time verification): HELD. LUAR-MUD .271 -> aligned Sonnet
  listwise rerank of top 50: .410 (+.140 [+.115, +.165], 132/16 wins/losses), $0.078/query.
- Prediction 3, part a (aligned beats generic): HELD. +.073 [+.054, +.094], 80/7.
- Prediction 3, part b (generic does not beat LUAR alone): FAILED. Generic rerank .337, +.066 [+.041, +.092]
  over LUAR. (Both OBLIQ papers found generic LLM reranking hurts on the real task; it helps on this
  synthetic set.)
