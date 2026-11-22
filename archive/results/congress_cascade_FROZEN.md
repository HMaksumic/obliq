# Congress cascade: frozen before the real run (2026-11-02)

Chosen on the synthetic pilot (congress_synthq, 65 hardest queries), before any real-query cascade score.

- Stage 0: RRF(dense, BM25 on post, dense + BM25 on the Sonnet transcript rewrite) [= the frozen "hyde" first stage; real rewrites already computed]
- Stage 1: Qwen3-Reranker-0.6B, model-card prompt format, instruction CONGRESS_INSTRUCT (src/cascade.py); reads the stage-0 top 5000;
  passages truncated to 2500 chars; new order = RRF(stage-0 rank, p(yes) rank), k=60.
- Stage 2: Qwen3-8B p(yes), CONGRESS_SYSTEM prompt; reads the stage-1 top 1000; new order = RRF(stage-1 rank, p(yes) rank).
- Stage 3: Sonnet 5.5 aligned listwise rerank (the ALIGNED prompt of congress_big.py, unchanged) of the stage-2 top 50, batch.

Reported rows: after each stage (local-only system = stage 2; full system = stage 3), nDCG@10 and recall at depth,
GPU-seconds and API $/query. This is the second scoring of the real Congress queries; the first (frozen 2026-11-02 morning,
stage 0 + Sonnet aligned top 50) gave .248 and stays reported.
