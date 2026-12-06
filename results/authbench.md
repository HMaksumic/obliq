# AuthBench: the frozen Writing-Style pipeline, English subset

Recorded 2026-11-22. **Status: complete.** The plan and cost estimate below were written before any API call; the run was approved and finished on all 200 queries ($8.19). Results are at the end. Code: `src/authbench.py`.

## Protocol (fixed before any Sonnet call)

- **Data:** AuthBench (arXiv 2609.06771), Hugging Face `MaoXun/AuthBench` at revision `375b3b1e`, official **test** split: 21,002 queries, 21,808 candidates (SHA-256 of the three files in the download log).
- **Candidate pool:** the official within-split pool. AuthBench's evaluator (`eval/evaluators.py`, `candidate_pool="all"`) and the paper rank every query against all 21,808 test candidates, every language. Queries are not in the pool, so nothing is excluded.
- **Queries:** English, 11-500 tokens (AuthBench's medium and long buckets), primary genre not `social_media` (LUAR-MUD was trained on Reddit), at least one positive in the pool. That gives 2,929 eligible queries, of which **200** were sampled with `random.Random(0)` from the sorted ids.
  - **By source:** news headlines (`babel_briefings`) 80, blogs (`blog_authorship`) 73, Amazon reviews 28, arXiv 15, StackExchange 4.
  - **By length:** 156 medium, 44 long.
  - **Positives:** every query has exactly 1 positive and a distinct author, so author-clustered CIs equal per-query CIs here.
- **Arms, frozen exactly as in run 3** (`results/run3_robust_FROZEN.md`); no tuning on AuthBench:
  - **LUAR alone:** raw LUAR-MUD cosine (revision-pinned);
  - **cascade:** Sonnet 5.5 yes/no on LUAR's top 50, 2 rounds of 25;
  - **robust Rocchio:** `feedback.CANDIDATE_B`: CSLS (k 10, weight 0.5), shrink 4, Style-Embedding 0.05, 5 rounds of 10. Its centering, hubness and style statistics come from the candidate pool, with no labels.
- **Verifier:** same prompt (`verifier.PROMPT`, "same author as the query"), `anthropic/claude-sonnet-5.5`, effort medium, 3,000-character cut (0.3% of candidates are that long), budget 50, through Prime's gateway. Within a query each document is judged once and shared by both arms.
- **Metrics:** nDCG@10 and R@100, plus the paper's S@5, nDCG@5 and MRR (MRR = 1 / rank of the first positive, as in AuthBench's `metrics.py`). Each comes with a 95% CI that resamples authors, 10,000 times. Paired differences: cascade - LUAR, robust - LUAR, robust - cascade. Breakdown by source.
- **Integrity:** each arm judges 50 unique documents per query; the cascade judges exactly LUAR's top 50; rankings are rebuilt from the cached verdicts and checked against the saved ones.

## Data checks

- **The data loads** and matches the dataset card's test counts (21,002 / 21,808 / 21,002).
- **Overlap with our tuning data:** robust Rocchio was selected on `writing_synth2`, which is built from the Blog Authorship Corpus, one of AuthBench's sources. 29 of AuthBench's 2,204 test blog texts share a 12-word run with `writing_synth2`. Among the 200 sampled queries, one does: **`mix_133883`** (blog), whose positive overlaps too, so that author was very likely in our tuning set. The sample was fixed before this check and is kept; results will be reported with and without that query.

## LUAR alone (200 queries, no API)

| Metric | Score [95% CI] |
|---|---|
| nDCG@10 | 0.178 [0.134, 0.226] |
| R@100 | 0.475 [0.405, 0.545] |
| S@5 | 0.200 [0.145, 0.260] |
| nDCG@5 | 0.158 [0.113, 0.206] |
| MRR | 0.160 [0.118, 0.206] |

- **By source:** S@5 is news 0.175, blogs 0.178, Amazon 0.179, arXiv 0.400, StackExchange 0.500 (n = 4).
- **Cascade ceiling:** the positive is in LUAR's top 50 for 37.5% of queries. The cascade can verify no more than that; robust Rocchio can reach further.

**Paper context (not directly comparable):** LUAR is not evaluated in the paper. Its English S@5, over *all* English test queries (every length and genre, social media included), is 0.270 for the best model (llama3-8b), 0.231 for multilingual-e5-large, and 0.146 / 0.126 / 0.149 for TF-IDF / n-gram / PPM (Table 9). Its per-genre and per-length tables pool all languages. A comparable reference would mean scoring those models on our 200 queries, which we have not done.

## Cost estimate (no API)

Both arms ran through the real verifier code with simulated verdicts (gold with 12% misses and 2-10% false alarms), so judged-document overlap and call structure are exact. Each call is priced from its rebuilt prompt at the token rate measured on run 3's Prime calls. **About 1,285 calls and $7.50 for the 200 queries ($0.0375 per query, both arms)**, nearly independent of the false-alarm rate. Texts are short: the median candidate is 97 characters.

- **Proposed cap: $12** (a 60% margin).
- **Command, after approval:** `OBLIQ_TASK=authbench_en python authbench.py run --final --backend prime --max-usd 12`. It is checkpointed per query and resumable, and processes queries in a fixed random order, so any stopping point leaves a random sample.

config: {"robust": {"alpha": 1.0, "beta": 2.0, "gamma": 1.0, "shrink": 4.0, "hub_k": 10, "hub_w": 0.5, "style_w": 0.05, "schedule": [10, 10, 10, 10, 10]}, "cascade": {"method": "cascade", "hp": {"alpha": null}, "schedule": [25, 25]}, "budget": 50, "model": "anthropic/claude-sonnet-5.5", "effort": "medium", "backend": "prime", "queries": 200, "seed": 0, "revision": "375b3b1e341c129ba9fdb02266ca379229dff79c", "cap_usd": 12}

## Results (2026-11-22, all 200 queries, $8.19 for 1,284 calls, no failures)

Author-clustered 95% CIs (200 queries, 200 authors). Logs: `results/authbench_run.txt`, `results/authbench_checks.txt`.

| Arm | S@5 | nDCG@5 | MRR | nDCG@10 | R@100 |
|---|---|---|---|---|---|
| LUAR alone | 0.200 [0.145, 0.260] | 0.158 [0.113, 0.206] | 0.160 [0.118, 0.206] | 0.178 [0.134, 0.226] | 0.475 [0.405, 0.545] |
| Cascade | 0.295 [0.235, 0.360] | 0.249 [0.193, 0.307] | 0.241 [0.189, 0.297] | 0.257 [0.203, 0.315] | 0.445 [0.375, 0.515] |
| **Robust Rocchio** | **0.325 [0.260, 0.390]** | **0.268 [0.213, 0.326]** | **0.264 [0.211, 0.318]** | **0.286 [0.231, 0.342]** | **0.510 [0.440, 0.580]** |

| Paired difference | S@5 | nDCG@5 | MRR | nDCG@10 | R@100 |
|---|---|---|---|---|---|
| Cascade - LUAR | +0.095 [+0.050, +0.145] | +0.090 [+0.052, +0.130] | +0.081 [+0.047, +0.118] | +0.079 [+0.044, +0.116] | -0.030 [-0.070, +0.005] |
| Robust - LUAR | +0.125 [+0.070, +0.185] | +0.110 [+0.067, +0.153] | +0.104 [+0.065, +0.144] | +0.108 [+0.067, +0.149] | +0.035 [-0.025, +0.095] |
| Robust - cascade | +0.030 [-0.010, +0.070] | +0.019 [-0.012, +0.050] | +0.022 [-0.008, +0.051] | +0.029 [-0.003, +0.061] | +0.065 [+0.010, +0.120] |

**By source** (nDCG@10 / S@5; small n):

| Source | n | LUAR | Cascade | Robust |
|---|---|---|---|---|
| News headlines | 80 | 0.153 / 0.175 | 0.207 / 0.250 | 0.251 / 0.287 |
| Blogs | 73 | 0.172 / 0.178 | 0.236 / 0.274 | 0.254 / 0.274 |
| Amazon reviews | 28 | 0.148 / 0.179 | 0.178 / 0.214 | 0.177 / 0.214 |
| arXiv | 15 | 0.306 / 0.400 | 0.709 / 0.733 | 0.744 / 0.867 |
| StackExchange | 4 | 0.500 / 0.500 | 0.500 / 0.500 | 0.608 / 0.750 |

- **Without `mix_133883`** (the query whose author overlaps our tuning data): essentially unchanged. Robust - LUAR S@5 +0.126 [+0.070, +0.181]; robust - cascade S@5 +0.030 [-0.010, +0.070].
- **Integrity checks, all passed:** all 200 done; each arm judged 50 unique documents per query; the cascade judged exactly LUAR's top 50; every verdict matches the cache, with no document judged twice; rankings rebuilt from the cached verdicts equal the saved ones.

### Reading

- **Verification helps clearly over LUAR alone,** and robust Rocchio helps most: S@5 0.200 to 0.325. **Robust Rocchio's edge over the cascade is not significant on the paper's metrics** (S@5 +0.030 [-0.010, +0.070]), though it is on R@100 (+0.065 [+0.010, +0.120]), since the loop finds positives outside LUAR's top 50.
- **The verifier is the bottleneck on these short texts.** Sonnet's false alarms are 10.1% on the cascade's candidates and 20.2% on robust Rocchio's, against 3-7% on Writing-Style. With one positive per query its precision is 6.0% and 4.0%. It accepts 5.4 (cascade) and 10.4 (robust) documents per query, and a wrongly accepted document is ranked first on 77-80% of queries. The frozen prompt and the "verified yes first" ranking were designed for long snippets with about nine positives each; neither was changed here.
- **Misses are 14.7-15.3% of the gold judged.**
- **Comparison with the paper:** now like-for-like; see the next section.

## Free references (no API): LUAR on all English, and the paper's best embedder on our 200

AuthBench's best retrieval model, multilingual-e5-large, was run exactly as its evaluator runs it: no prefixes, masked mean pooling, L2 normalization, max length 512, fp32, revision `3d7cfbd`. Pool and metrics as above. Code: `authbench.py english-embed`, `english`, `vs-e5`. Output: `results/authbench_english.txt`.

**The replication check passes:** e5 scores **S@5 0.231 on all 4,862 English test queries, the paper's figure exactly** (Table 9, en). The pool, metrics and embedding protocol are therefore reproduced.

| S@5 [95% CI] | LUAR alone | e5 alone |
|---|---|---|
| All English (4,862) | 0.218 [0.206, 0.229] | 0.231 [0.219, 0.243] |
| Eligible subset: medium/long, not social media (2,929) | 0.220 [0.205, 0.235] | 0.226 [0.211, 0.241] |
| Our 200 | 0.200 [0.145, 0.255] | 0.255 [0.195, 0.315] |
| Social media (1,587) | 0.226 [0.205, 0.246] | 0.257 [0.236, 0.279] |
| Short, 1-10 tokens (555) | 0.097 [0.074, 0.123] | 0.124 [0.097, 0.153] |
| Medium, 11-100 tokens (3,325) | 0.178 [0.165, 0.191] | 0.205 [0.192, 0.219] |
| Long, 101-500 tokens (891) | 0.434 [0.402, 0.467] | 0.391 [0.358, 0.422] |
| Extra long, >500 tokens (91) | 0.286 [0.198, 0.385] | 0.253 [0.165, 0.341] |

- **LUAR alone on all English (S@5 0.218)** would sit just below e5 (0.231) and above the lexical baselines (0.126-0.149) in the paper's English table, below its best model (0.270).
- **LUAR is not inflated on social media** (0.226, close to its overall score). The Reddit concern behind excluding it does not show up as an advantage here.
- **Our 200 are slightly easier for e5** than the eligible subset as a whole (0.255 vs 0.226), which is within sampling error.

**Paired on our 200 queries, against e5 alone** (author-clustered 95% CIs):

| | S@5 | nDCG@5 | MRR | nDCG@10 | R@100 |
|---|---|---|---|---|---|
| LUAR - e5 | -0.055 [-0.125, +0.015] | -0.039 [-0.095, +0.018] | -0.026 [-0.082, +0.028] | -0.025 [-0.083, +0.030] | +0.065 [-0.015, +0.140] |
| Cascade - e5 | +0.040 [-0.025, +0.110] | +0.052 [-0.003, +0.107] | +0.055 [+0.005, +0.108] | +0.055 [+0.001, +0.109] | +0.035 [-0.040, +0.110] |
| **Robust - e5** | **+0.070 [+0.005, +0.140]** | **+0.071 [+0.017, +0.126]** | **+0.077 [+0.027, +0.129]** | **+0.083 [+0.030, +0.138]** | **+0.100 [+0.025, +0.175]** |

**Robust Rocchio beats the paper's best retrieval model on every metric on the same 200 queries,** although the S@5 margin only just clears zero. That is a comparison with e5 alone, an embedder, while robust Rocchio spends about $0.04 per query on Sonnet. The paper's best English model (llama3-8b, 0.270 over all English) was not run on our subset.
