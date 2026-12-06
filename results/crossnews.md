# CrossNews subsample: the frozen Writing-Style pipeline, live verifier

Recorded 2026-12-04. **Status: complete.** Cap of $65 approved 2026-12-04; the run finished on all 399 queries ($52.06). The plan was written before any API call. Code: `src/crossnews.py`.

## Protocol (fixed before any Sonnet call)

- **Data:** CrossNews (Ma et al., AAAI 2025), gold split from `github.com/mamarcus64/CrossNews` (`raw_data.zip`, Git LFS), `data/crossnews_raw/crossnews_gold.json`, SHA-256 `451704150959a7e7cf075666cc64d7f8b150a3de1d646a95a282c78a12e7eafe` (221,420 texts, 500 authors).
- **Our subsample, not the paper's protocol** (the same set as the simulated screen in `results/crossnews_screen.txt`):
  - articles only (tweets dropped, median 18 words); articles with "By " in the first 60 characters dropped (149); a leading dateline stripped; articles under 60 words dropped;
  - authors with at least 10 remaining articles: **399 of 500**; 10 articles sampled per author with `np.random.default_rng(0)`;
  - the first sampled article is the **query**, the other **9 are gold**; the corpus is all **3,990** sampled articles; each query's own article is excluded from its results;
  - queries by outlet: Times of India 170, Guardian 155, NYT 74.
- **Known limits, stated before the run:** the 10-per-author design and the 3,990-document pool are our choices (no filler); 101 authors with mostly short articles are excluded; LUAR's top 10 come from the query's own outlet 96% of the time (screen), so outlet house style is a confound; beat reporters make topic partly informative.
- **Arms, frozen exactly as in run 3** (`results/run3_robust_FROZEN.md`); no tuning on CrossNews:
  - **LUAR alone:** raw LUAR-MUD cosine (revision-pinned): nDCG@10 0.185, R@100 0.441 (no API);
  - **cascade:** Sonnet 5.5 yes/no on LUAR's top 50, 2 rounds of 25;
  - **robust Rocchio:** `feedback.CANDIDATE_B`: CSLS (k 10, weight 0.5), shrink 4, Style-Embedding 0.05, 5 rounds of 10. Centering, hubness and style statistics come from this corpus, with no labels.
- **Verifier:** same prompt (`verifier.PROMPT`, "same author as the query", judge style not topic), `anthropic/claude-sonnet-5.5`, effort medium, 3,000-character cut, budget 50, through Prime's gateway. Within a query each document is judged once and shared by both arms.
- **Order:** queries processed in `np.random.default_rng(0)` permutation order, so any completed prefix is a random sample.
- **Primary analysis:** robust − cascade, nDCG@10 at budget 50, 95% bootstrap CI over queries (one query per author, so query and author resampling coincide).
- **Secondary:** cascade − LUAR, robust − LUAR; R@100; gold found; verifier miss and false-alarm rates per arm; breakdown by outlet.
- **Predictions** (from the simulated screen, Sonnet's Writing error rates): robust − cascade about **+0.10** nDCG@10 (screen: +0.097 [+0.083, +0.111]); smaller than on Writing (+0.227, run 3). If Sonnet's false-alarm rate on news prose is well above Writing's 4–8%, the gain shrinks toward the screen's weak-verifier value (+0.055).
- **Integrity checks:** completed set equals the order prefix; each arm judged 50 unique, non-excluded documents per query; every verdict comes from the cache.

## Cost estimate (no API)

`crossnews.py estimate`: both arms through the real `Verifier` with simulated verdicts, each call priced from its rebuilt prompt at run 3's measured Prime rate. **2,519 calls, $50.24 for 399 queries** ($0.126/query) at miss 12% / false alarm 5%; $49.53 at false alarm 10%. No verdicts are cached from earlier runs (new corpus).

- **Proposed cap: $65** (30% margin, as in run 4). The run never starts a query the remaining budget cannot finish.
- **Command:** `OBLIQ_TASK=crossnews python crossnews.py run --final --backend prime --max-usd 65`. Checkpoints: `runs/crossnews/verdicts.jsonl`, `runs/crossnews/queries_done.jsonl`.

config: {"robust": {"alpha": 1.0, "beta": 2.0, "gamma": 1.0, "shrink": 4.0, "hub_k": 10, "hub_w": 0.5, "style_w": 0.05, "schedule": [10, 10, 10, 10, 10]}, "cascade": {"method": "cascade", "hp": {"alpha": null}, "schedule": [25, 25]}, "budget": 50, "model": "anthropic/claude-sonnet-5.5", "effort": "medium", "backend": "prime", "queries": 399, "per_author": 10, "seed": 0, "raw_sha256": "451704150959a7e7cf075666cc64d7f8b150a3de1d646a95a282c78a12e7eafe", "cap_usd": 65}

## Outcome (2026-12-05): all 399 queries done, $52.06 of the $65 cap

| Budget 50, 399 queries, nDCG@10 [95% CI] / R@100 / gold found | |
|---|---|
| LUAR alone | 0.185 [0.164, 0.206] / 0.441 / – |
| Cascade | 0.337 [0.309, 0.364] / 0.442 / 0.335 |
| **Robust Rocchio** | **0.384** [0.354, 0.416] / 0.543 / 0.446 |

- **Primary, robust − cascade:** **+0.048 [+0.033, +0.062]**; robust better on 196 queries, worse on 111.
- **Secondary:** cascade − LUAR +0.152 [+0.135, +0.169]; robust − LUAR +0.200 [+0.177, +0.223]. R@100: robust 0.543 vs cascade 0.442.
- **Verifier:** on the cascade's judgments misses 16.5%, false alarms 9.2%, precision 36.8%; on robust's, misses 16.0%, false alarms 15.2%, precision 32.5% (Writing, run 4: false alarms 4.1% / 8.1%).
- **By outlet (LUAR / cascade / robust):** NYT (74) 0.195 / 0.292 / 0.333; Guardian (155) 0.238 / 0.429 / 0.495; Times of India (170) 0.131 / 0.272 / 0.306.
- **Prediction:** about +0.10 robust − cascade: **not confirmed**; the gain is half that, close to the screen's weak-verifier value (+0.055). Sonnet's false-alarm rate on news prose is about twice its Writing rate, which is the outcome the plan named as the reason the gain would shrink.
- **Integrity:** completed set is the order prefix (all 399); each arm judged 50 unique, non-excluded documents on every query (checked in `crossnews.py report`).
- Log: `results/crossnews_run.txt`.
