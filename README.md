# obliq-retrieval

Retrieval for oblique queries on the [OBLIQ-Bench](https://huggingface.co/datasets/dianetc/OBLIQ-Bench) Math Meta-Program task. Given a math problem, the task is to find other problems that need the same core reasoning pattern, even when they come from a different field and share no vocabulary. The corpus has 3,508 problems and 151 queries.

The central idea is to split two jobs that a retriever usually does at once:

- **Categorizing:** deciding which concepts matter, here which proof strategies exist. A large model does this once, offline.
- **Classifying:** recognizing those concepts in each problem. A small local model does this for every document and every query.

On the 101 held-out test queries, our best system reaches **0.229 NDCG@10**, against 0.117 for the original dense baseline. Taxonomy fusion reaches 0.206 before reranking. On all 151 queries these systems score 0.221 and 0.200, against 0.161 for the paper's best published system (a GPT-5.2 agent).

## Method

Each component is a separate retrieval signal. They are combined by reciprocal-rank fusion (RRF, k = 60) with no learned weights.

### 1. Probe vectors

A probe is a yes/no question about an abstract proof move, for example "Does the solution interchange the order of summation to simplify a double sum?"

- **Generating the bank.** Claude Opus 5.5 wrote 1,496 candidate probes from 300 sampled corpus problems; benchmark queries and their source problems were never shown. We removed near-duplicates (embedding cosine ≥ 0.9), clustered the rest with k-means, and kept the probe nearest each centroid. That leaves K = 500 probes (`probes/bank_k500.json`).
- **Annotating.** Qwen3-8B answers every probe for every problem, fp16 on V100s with thinking disabled. The probe value is p(yes) = sigmoid(logsumexp(Yes logits) − logsumexp(No logits)) at the answer position.
  - Each document is read once, and its KV cache is reused across all 500 probe suffixes.
  - Only the Yes/No rows of the output head are computed.
  - This takes about 6.4 GPU-hours for the corpus.
- **Queries are problems too.** Each query wraps a math problem in a fixed instruction, so we strip the wrapper, annotate the problem with the same probes, and compare probe vectors by cosine. Search needs no model call beyond annotating the query.
- **Fusion.** Probe scores are fused with Qwen3-Embedding-0.6B dense scores. This "probes + dense" run is the first stage for everything below.

### 2. Solution sketches (optional)

Problem statements rarely reveal how a problem is solved. Claude Sonnet 5.5 wrote a 120–250-word solution sketch for every problem through the Message Batches API ($23 for the corpus, `sketches/`). Sketches can be added to the annotator's input, and they are shown to the reranker. They give only a small, non-significant gain for the probes, and they help the reranker.

### 3. Meta-program taxonomy (categorize once, classify cheaply)

- **Categorize.** One Claude Opus 5.5 call reads the key idea of every corpus problem (the first paragraph of its sketch, about 190k tokens in total). It returns a two-level taxonomy: 35 families and 198 meta-programs, each defined by method rather than subject area. Cost: $1.64. Output: `taxonomy/taxonomy.json`.
- **Classify.** Each meta-program definition becomes one yes/no probe (`probes/bank_taxonomy.json`), and Qwen3-8B answers all 198 for every problem and query, using the same annotator as above (4.9 GPU-hours). A problem's labels are its three highest-scoring meta-programs, weighted 1, 1/2, 1/3.
- **Retrieve.** Three rankings are fused by RRF:
  1. meta-program overlap with the query;
  2. family overlap with the query;
  3. the probes + dense first stage, which also breaks ties within (1) and (2).

The taxonomy raises recall, unlike a reranker, because it finds relevant problems the first stage never surfaced.

### 4. LLM reranker (optional, about $0.07–0.12 per query)

Claude Sonnet 5.5 sees the query and the top 50 candidates, each with its sketch. The candidates are shuffled so the first-stage order can't anchor the judge. It grades each candidate 0–3 on sharing the query's key insight, in one structured-output call. The final order is by grade, then by first-stage rank. "Stacked" means reranking the taxonomy's top 50 rather than the first stage's.

### Evaluation protocol

- **Metrics:** NDCG@10 and Recall@100 on the gold `qrels.tsv`, with `per_query_excluded_ids.json` masked. Pooled-label NDCG is also reported.
- **Split:** the 151 queries are split once at random (seed 0) into 50 dev and 101 test queries (`rerank/split.json`). Every design choice for the taxonomy and the reranker was made on dev, and each kept system was run once on test.
- **Statistics:** 95% confidence intervals come from a paired bootstrap over queries (10,000 resamples).

## Results

### Main results

| System | Test NDCG@10 | Test R@100 | Test pooled NDCG@10 | All-151 NDCG@10 | Δ vs dense, test [95% CI] | API calls per query |
|---|---|---|---|---|---|---|
| BM25S (Lucene, stemmed) | .064 | .196 | .080 | .059 | −.052 [−.081, −.026] | none |
| Dense, Qwen3-Embedding-0.6B | .117 | .306 | .146 | .114 | — | none |
| *Paper: Gemini-Embedding-2* | | | | *.144* | | |
| *Paper: GPT-5.2 agent* | | | | *.161* | | |
| Probes alone (problem only) | .158 | .356 | .187 | .154 | +.042 [+.015, +.070] | none |
| Probes + dense (problem only), the first stage | .165 | .372 | .200 | .163 | +.048 [+.030, +.067] | none |
| Probes alone (with sketches) | .149 | .346 | .170 | .139 | +.032 [+.001, +.063] | 1 (sketch) |
| Probes + dense (with sketches) | .185 | .400 | .222 | .177 | +.069 [+.043, +.095] | 1 (sketch) |
| IDF probes + dense (with sketches) | .180 | **.454** | .225 | .173 | +.064 [+.037, +.091] | 1 (sketch) |
| Taxonomy match alone | .175 | .371 | .209 | .174 | +.058 [+.028, +.089] | see sketch caveat |
| **Taxonomy + first stage, fused** | **.206** | .445 | .240 | .200 | +.089 [+.053, +.124] | see sketch caveat |
| Sonnet rerank of the first stage's top 50 | .191 | .372 | .245 | .194 | +.074 [+.045, +.106] | 2 (sketch, judge) |
| **Sonnet rerank of the taxonomy's top 50 (stacked)** | **.229** | .445 | **.272** | **.221** | **+.113 [+.071, +.156]** | 2 (sketch, judge) |

The stacked system beats the reranked first stage on test by +.038 [+.009, +.071]. Its edge over the taxonomy alone, +.024 [−.009, +.059], is not significant. All-151 numbers include the dev queries; use them only to compare with the paper. Regenerate this table by running `python summary.py` from `src/`.

The lexical baseline uses BM25S with lowercased regex tokens, English stopword removal and stemming, a separate configuration from the original paper's `rank_bm25` baseline. A [reproduction audit](docs/reproduction_audit.md) reproduces the .059 score, checks the metrics against `trec_eval`, and re-scores OBLIQ-IR's released Math rankings on the same query splits. Its CPU-only runner is `python src/audit_reproduction.py --download` after installing `requirements-audit.txt`.

### Reranker ablations (dev, 50 queries)

| Variant | Dev NDCG@10 |
|---|---|
| First stage, no rerank | .158 |
| Taxonomy, no rerank | .188 |
| 0–3 grader, Sonnet 5.5 | .200 |
| 0–3 grader, Opus 5.5 | .194 |
| Describe each candidate's key insight, then grade 0–10 | .187 |
| "Meta-program" framing of relevance | .199 |
| In-context clustering of the query and candidates | .168 |
| Top 100 from the IDF first stage, in two calls of 50 | .178 |
| **0–3 grader on the taxonomy's top 50 (stacked)** | **.205** |

Effort high, pseudo-relevance feedback from the judge's picks, and averaging several judges' grades also gave no gain.

### A small model classifies as well as a large one

On the 1,720 problems that both models labeled into the same taxonomy (dev queries, retrieval restricted to those problems):

| Classifier | NDCG@10 | R@100 |
|---|---|---|
| First stage, no taxonomy | .047 | .146 |
| Claude Sonnet 5.5 (picks up to 3 meta-programs from the full list, 20 problems per call) | .072 | .207 |
| **Qwen3-8B (one yes/no probe per meta-program, local)** | **.096** | .202 |

### What the benchmark's labels look like

- **The gold labels are clusters.** Only 180 of the 3,508 problems are ever gold. Each query's gold set is the other members of its cluster.
- **One cluster dominates.** A single 38-problem cluster covers 36 of the 151 queries: "evaluate a series or integral in closed form via special constants".
- **That cluster is label-incomplete.** The corpus holds many unlabeled problems of exactly the same kind.
- **So the reranker behaves differently by cluster size:**
  - On the smaller clusters the judge separates gold from non-gold well (AUC 0.80–0.88), and stacking lifts dev NDCG@10 from .147 to .201.
  - On the giant cluster the judge is at chance (AUC 0.53–0.57), and stacking lowers dev NDCG@10 from .334 to .220.
- **The simple oracle overstates what's achievable.** Perfectly reordering the taxonomy's top 50 would give .519 on all queries, but most of that headroom sits in the cluster no content-based system can resolve.

## Repository layout

| Path | Contents |
|---|---|
| `src/get_data.sh` | Downloads the Math task into `data/math/` |
| `src/common.py` | Data loading, query unwrapping, NDCG@10 and Recall@100 |
| `src/baselines.py` | BM25 and Qwen3-Embedding-0.6B baselines |
| `src/make_probes.py` | Probe-bank generation (Opus 5.5), dedupe and k-means |
| `src/make_sketches.py` | Solution sketches (Sonnet 5.5): Batches API for the corpus, direct calls for queries |
| `src/annotate_hf.py` | Qwen3-8B probe annotator with manual prefix KV caching |
| `src/annotate.py` | Shared prompt helpers and shard merging (its vLLM path does not run on V100) |
| `src/pipeline.sh`, `src/recover.sh` | Sharded annotation across GPUs; redo of a lost shard |
| `src/score.py` | Probe scoring (cos, hard, IDF, z) and RRF with dense |
| `src/analyze.py` | Loss analysis of the probe runs |
| `src/rerank.py` | First listwise 0–3 reranker (Batches API) |
| `src/rerank2.py` | Reranker experiments on the dev/test split |
| `src/prf.py` | Pseudo-relevance feedback from judge grades |
| `src/taxonomy.py`, `src/tax_annotate.sh` | Taxonomy induction, classification and evaluation |
| `src/summary.py` | The main results table |
| `src/audit_reproduction.py` | Pinned-data BM25 comparisons, independent metric checks and OBLIQ-IR reference replay |
| `probes/` | Probe candidates, the K = 500 bank and the taxonomy probe bank |
| `sketches/` | Sonnet solution sketches for the corpus and the queries |
| `taxonomy/` | The Opus taxonomy and Sonnet's labels for half the corpus |
| `rerank/` | The dev/test split and every reranker run's grades |
| `results/` | Saved result tables |
| `docs/` | The original proposal and a progress report |

Not committed: the benchmark data, Qwen annotations (`annotations/`, about 30 MB of `.npy`), dense scores and embeddings (`runs/`), and logs. Each can be regenerated with the steps below.

## Reproducing

The work was done on 8× V100-32GB (sm_70, CUDA driver ≤ 12.9), with two virtual environments:

- **`.venv`:** torch 2.14.1+cu126, sentence-transformers 6.2.0, bm25s 0.3.15, PyStemmer 3.1.0, anthropic 2.3.0, scikit-learn 1.7.2, numpy 2.2.6. Used for baselines, API calls and scoring.
- **`.venv-vllm`:** torch 2.6.0, transformers 4.51.3. Used for Qwen3-8B annotation. Despite the name, vLLM's prefix-caching kernel fails on V100, so annotation uses plain transformers.

Run the scripts from `src/` with `ANTHROPIC_API_KEY` set. Sketches, probes, the taxonomy and all reranker grades are committed, so the API steps (marked $) can be skipped.

1. `./get_data.sh`
2. `python baselines.py`: BM25 and dense, written to `runs/`.
3. $ `python make_probes.py`: $1.49, Opus 5.5.
4. $ `python make_sketches.py submit`, then `collect`, then `python make_sketches.py queries`: about $25.
5. `./pipeline.sh`: probe annotation of the corpus and the queries, without and with sketches, on GPUs 1–5 (about 6.4 GPU-hours per variant). It then runs `score.py`. As written, it expects the problem-only corpus shards to have been launched by hand; see the comment in the script.
6. $ `python taxonomy.py induce`: $1.64, Opus 5.5.
7. `./tax_annotate.sh`: Qwen3-8B taxonomy classification, 4.9 GPU-hours. Then run `python taxonomy.py eval --split test`.
8. $ `python rerank.py submit --variant sketch`, then `collect` (about $8), and `python rerank2.py run --variant grade-tax --split test` (about $11).
9. `python summary.py`

Total API spend for the whole project, including every ablation, was about $98.

## Caveats

- The taxonomy annotation launcher includes generated query sketches by default. Its per-query cost needs to include sketch generation unless sketches are already available; a no-query-sketch taxonomy run has not been verified in the reproduction audit.
- Only the Math task has been run so far.
- The dense baseline is small (0.6B). A larger embedder, such as Qwen3-Embedding-8B, has not been tried yet.
- Dev and test queries come from the same clusters. The taxonomy is unsupervised, but the reranker variant was chosen on dev queries from those clusters.
- Every result is a single run, so there is no estimate of run-to-run variance from LLM sampling.
