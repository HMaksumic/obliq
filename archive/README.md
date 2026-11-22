# Archive: Math, Twitter-Conflict and Congress

On 2026-11-22 the group decided to focus on Writing-Style (see the [top-level README](../README.md)). This folder keeps the earlier work on the other three OBLIQ-Bench tasks, and the cross-task diagnostics, as a record.

**How to read it.** Everything below is the project README as of commit `58e902a`, unchanged. Its paths are relative to the repo root at that commit. Since then, the non-Writing files have moved under `archive/` with the same relative paths: `src/tw_rerank.py` is now `archive/src/tw_rerank.py`, `results/final_big_math.txt` is now `archive/results/final_big_math.txt`, and so on.

**How to run it.** The archived code is not runnable in place: each script resolves `data/` and `runs/` relative to its own parent folder, which is now `archive/`. To rerun anything here, check out the pre-archive commit (`git switch --detach 58e902a`). `archive/src/` also holds the pre-archive copies of `common.py`, `score.py`, `baselines.py` and `get_data.sh`, which the archived scripts import or call. The top-level copies were trimmed to what Writing-Style uses.

What moved here:
- **Code:** `src/` (Math probes, taxonomy and rerankers; Twitter glosses, HyDE and rerankers; Congress rewrite and cascade; the local Qwen judge; synthetic-set builders for the three tasks; `extractability.py`, `recall_geometry.py`, the enrichment and dense-8B baselines; `qac_poolbias.py`).
- **Launch scripts:** `scripts/`.
- **Data and outputs:** `synthetic/` (Math, Twitter, Congress sets), `probes/`, `sketches/`, `taxonomy/`, `rerank/`, `extractability/`, and `results/` for those tasks (including `qac_sim_twitter_synth2.txt`).
- **Documents:** `docs/proposal.md`, `docs/progress_report.md`, `docs/results.html` (the four-task results page).
- **Math reproduction audit** (merged from `main` after the refocus): `docs/reproduction_audit.md`, `results/reproduction_audit.json`, `src/audit_reproduction.py` and `requirements-audit.txt`. It checks the Math BM25 baseline, the metrics against `trec_eval`, and OBLIQ-IR's released Math rankings. Its imports and inputs (`archive/src/common.py`, `archive/rerank/split.json`, pinned downloads into the gitignored `archive/runs/reproduction_audit/inputs/`) all resolve inside `archive/`, so it should run in place, CPU-only: `pip install -r archive/requirements-audit.txt`, then `python archive/src/audit_reproduction.py --download`. It has not been rerun since the move.

The Writing-Style parts of the text below are now covered in the top-level README. `extractability/PREDICTION_writing.md` moved to `results/PREDICTION_writing.md`.

---

# obliq-retrieval

Retrieval for oblique queries on four tasks of [OBLIQ-Bench](https://huggingface.co/datasets/dianetc/OBLIQ-Bench). In an oblique query, the relevance criterion is a latent attribute that the text does not state. The tasks:

- **Math Meta-Program** (3,508 problems, 151 queries): find problems that share a proof strategy.
- **Twitter-Conflict** (72k tweets, 281 queries): find tweets that take a stance implicitly.
- **Writing-Style** (512 queries): find snippets by the same author, whatever the topic.
- **Congress Hearings** (213,650 passages, 254 queries): find the hearing moment that a hazy, partly wrong recollection describes.

Class project. A results page for sharing is in `docs/results.html`.

## Approach

The approach has the same parts on every task:

1. **Index time.** Write down the latent attribute each document is about. An LLM or a small local model writes descriptions or labels, or a specialized encoder embeds the attribute.
2. **Query time.** Translate the query into that space, for example by writing an example document for it.
3. **First stage and screening.** Fuse the signals with reciprocal-rank fusion (RRF, k = 60) and screen cheaply. Screening uses a local Qwen3-8B p(yes) judge, or, on Congress, a cascade of local judges.
4. **Verification.** A frontier model (Claude Sonnet 5.5) reranks the top 50–100. It is told to judge exactly the relevance criterion the query states, for example "implicit stance" or "same author, ignore topic", not general topical relevance.

## Headline results

Gold nDCG@10 on the full official query sets. Baselines are from the OBLIQ-Bench paper and from OBLIQ-IR (arXiv 2609.29649). Our BM25 and dense reproductions match the paper within 0.01. $/query is the online API price of query-time calls; one-time index costs are excluded.

| Task (queries) | BM25 | Qwen3-Emb 0.6B | Gemini-Emb-2 | GPT-5.2 agent | OBLIQ-IR | **Ours** | Our API $/query |
|---|---|---|---|---|---|---|---|
| Math (151) | .059 | .114 | .144 | .161 | .171 | **.229** | 0.121 |
| Twitter-Conflict (281) | .001 | .007 | .068 | .141 | .177 | **.198** | 0.055 |
| Writing-Style (512) | .073 | .044 | .164 | .061 | .211 | **.360** | 0.077 |
| Congress (254), rewrite + Sonnet | .004 | .002 | .059 | .183 | .281 | .248 | 0.078 |
| Congress (254), local cascade + Sonnet | | | | | .281 | **.286** | 0.078 |

- **Congress was scored twice.** The two rows are two frozen configurations, and both are reported. The cascade's .286 vs OBLIQ-IR's .281 is within noise (one gold passage per query, standard error about ±.025).
- **Our gains depend on a frontier model at query time.** Without one, our systems trail OBLIQ-IR (Twitter .070 local-only vs .177). OBLIQ-IR uses a fine-tuned 3B retriever and a 27B open-weights reranker.

Full tables per task are in `results/final_big_{math,twitter,writing,congress}.txt`.

## Main findings

1. **Verifier alignment matters more than reranker size.** LLM rerankers drift toward topical relevance.
   - **Twitter:** every query asks for tweets that take a stance *implicitly*. Telling the reranker so took Twitter from .127 to .169.
   - **Writing-Style:** "same author, judge style, ignore topic" beat a generic relevance prompt on 80 of 87 decided synthetic queries (+.073, 95% CI +.054 to +.094).
2. **Target the attribute, not generic meaning.** On Math, EnrichIndex-style generic enrichment adds +.016 over dense, and attribute-targeted probes and taxonomy add +.049. On Writing-Style, the best attribute representation is a specialized authorship encoder (LUAR-MUD), and LLM style descriptions hurt.
3. **Recall is a verification-depth problem, not a navigation problem.**
   - **Graph expansion loses.** On synthetic sets, expanding the top 100 through kNN or hearing-structure graphs loses to simply ranking deeper with the same number of documents (`results/recall_geometry.txt`).
   - **Gold is reachable.** It usually sits in the cheap first stage's top 10k (real Congress R@10k .654).
   - **What helped:** screening deeper with local judges. On Congress, a Qwen3-8B stage over the top 1,000 lifted the system from .248 to .286.
4. **Synthetic tuning sets overestimate real performance, sometimes in direction.** Examples:
   - **Rewrite recall:** a Sonnet query rewrite inflates recall on Sonnet-written synthetic queries (self-inversion).
   - **Cascade stage 1:** the Qwen3-Reranker-0.6B stage raised R@1000 from .646 to .800 on synthetic Congress, but lowered it from .406 to .366 on the real queries.

## Evaluation protocol

- **Synthetic tuning sets.** Every configuration was chosen on synthetic tuning queries built per task (`synthetic/`):
  - **Math, Twitter, Congress:** LLM-written queries over the real corpus.
  - **Writing-Style:** an external blog-authorship corpus.
- **Real queries are test-only.** Each was scored only by frozen configurations, and every real scoring is reported:
  - **Twitter:** five frozen configurations, one per row of its ablation.
  - **Congress:** two.
  - **Math and Writing-Style:** one each.
- **Exceptions:**
  - **Math:** some components (taxonomy, sketch probes) were designed earlier, on a 50/101 dev/test split of the real queries. That work is described under Math below.
  - **Twitter:** tuning used implicit-only labels that we reconstructed from the paper's description of how gold was built (`src/tw_implicit.py`).
- **Frozen configurations** are recorded before the run, for example `results/congress_cascade_FROZEN.md`. Prediction files filed before building Writing-Style and Congress are in `extractability/PREDICTION_*.md`, with their outcomes appended.

## Math Meta-Program

The first Math system needed no API at query time; it is described below. The final system adds a Sonnet query sketch to the first stage and a Sonnet rerank of the top 50 (`src/math_big.py`).

| Math, all 151 queries | nDCG@10 | pooled | R@100 | $/query |
|---|---|---|---|---|
| Probes + dense, no API | .163 | .198 | .370 | 0 |
| Sonnet query sketch + taxonomy/probes first stage | .213 | .249 | .472 | 0.010 |
| + Sonnet rerank, top 50 (frozen) | **.229** | .269 | .472 | 0.121 |

The central idea is to split two jobs that a retriever usually does at once:

- **Categorizing:** deciding which concepts matter, here which proof strategies exist. A large model does this once, offline.
- **Classifying:** recognizing those concepts in each problem. A small local model does this for every document and every query.

The sections below cover the original no-API system and its experiments on a 50/101 dev/test split of the real queries.

### Method

Each component is a separate retrieval signal. They are combined by reciprocal-rank fusion (RRF, k = 60) with no learned weights.

#### 1. Probe vectors

A probe is a yes/no question about an abstract proof move, for example "Does the solution interchange the order of summation to simplify a double sum?"

- **Generating the bank.** Claude Opus 5.5 wrote 1,496 candidate probes from 300 sampled corpus problems; benchmark queries and their source problems were never shown. We removed near-duplicates (embedding cosine ≥ 0.9), clustered the rest with k-means, and kept the probe nearest each centroid. That leaves K = 500 probes (`probes/bank_k500.json`).
- **Annotating.** Qwen3-8B answers every probe for every problem, fp16 on V100s with thinking disabled. The probe value is p(yes) = sigmoid(logsumexp(Yes logits) − logsumexp(No logits)) at the answer position.
  - Each document is read once, and its KV cache is reused across all 500 probe suffixes.
  - Only the Yes/No rows of the output head are computed.
  - This takes about 6.4 GPU-hours for the corpus.
- **Queries are problems too.** Each query wraps a math problem in a fixed instruction, so we strip the wrapper, annotate the problem with the same probes, and compare probe vectors by cosine. Search needs no model call beyond annotating the query.
- **Fusion.** Probe scores are fused with Qwen3-Embedding-0.6B dense scores. This "probes + dense" run is the first stage for everything below.

#### 2. Solution sketches (optional)

Problem statements rarely reveal how a problem is solved. Claude Sonnet 5.5 wrote a 120–250-word solution sketch for every problem through the Message Batches API ($23 for the corpus, `sketches/`). Sketches can be added to the annotator's input, and they are shown to the reranker. They give only a small, non-significant gain for the probes, and they help the reranker.

#### 3. Meta-program taxonomy (categorize once, classify cheaply)

- **Categorize.** One Claude Opus 5.5 call reads the key idea of every corpus problem (the first paragraph of its sketch, about 190k tokens in total). It returns a two-level taxonomy: 35 families and 198 meta-programs, each defined by method rather than subject area. Cost: $1.64. Output: `taxonomy/taxonomy.json`.
- **Classify.** Each meta-program definition becomes one yes/no probe (`probes/bank_taxonomy.json`), and Qwen3-8B answers all 198 for every problem and query, using the same annotator as above (4.9 GPU-hours). A problem's labels are its three highest-scoring meta-programs, weighted 1, 1/2, 1/3.
- **Retrieve.** Three rankings are fused by RRF:
  1. meta-program overlap with the query;
  2. family overlap with the query;
  3. the probes + dense first stage, which also breaks ties within (1) and (2).

The taxonomy raises recall, unlike a reranker, because it finds relevant problems the first stage never surfaced.

#### 4. LLM reranker (optional, about $0.07–0.12 per query)

Claude Sonnet 5.5 sees the query and the top 50 candidates, each with its sketch. The candidates are shuffled so the first-stage order can't anchor the judge. It grades each candidate 0–3 on sharing the query's key insight, in one structured-output call. The final order is by grade, then by first-stage rank. "Stacked" means reranking the taxonomy's top 50 rather than the first stage's.

#### Evaluation protocol

- **Metrics:** NDCG@10 and Recall@100 on the gold `qrels.tsv`, with `per_query_excluded_ids.json` masked. Pooled-label NDCG is also reported.
- **Split:** the 151 queries are split once at random (seed 0) into 50 dev and 101 test queries (`rerank/split.json`). Every design choice for the taxonomy and the reranker was made on dev, and each kept system was run once on test.
- **Statistics:** 95% confidence intervals come from a paired bootstrap over queries (10,000 resamples).

### Results

#### Main results

| System | Test NDCG@10 | Test R@100 | Test pooled NDCG@10 | All-151 NDCG@10 | Δ vs dense, test [95% CI] | API calls per query |
|---|---|---|---|---|---|---|
| BM25 | .064 | .196 | .080 | .059 | −.052 [−.081, −.026] | none |
| Dense, Qwen3-Embedding-0.6B | .117 | .306 | .146 | .114 | — | none |
| *Paper: Gemini-Embedding-2* | | | | *.144* | | |
| *Paper: GPT-5.2 agent* | | | | *.161* | | |
| Probes alone (problem only) | .158 | .356 | .187 | .154 | +.042 [+.015, +.070] | none |
| Probes + dense (problem only), the first stage | .165 | .372 | .200 | .163 | +.048 [+.030, +.067] | none |
| Probes alone (with sketches) | .149 | .346 | .170 | .139 | +.032 [+.001, +.063] | 1 (sketch) |
| Probes + dense (with sketches) | .185 | .400 | .222 | .177 | +.069 [+.043, +.095] | 1 (sketch) |
| IDF probes + dense (with sketches) | .180 | **.454** | .225 | .173 | +.064 [+.037, +.091] | 1 (sketch) |
| Taxonomy match alone | .175 | .371 | .209 | .174 | +.058 [+.028, +.089] | none |
| **Taxonomy + first stage, fused** | **.206** | .445 | .240 | .200 | +.089 [+.053, +.124] | **none** |
| Sonnet rerank of the first stage's top 50 | .191 | .372 | .245 | .194 | +.074 [+.045, +.106] | 2 (sketch, judge) |
| **Sonnet rerank of the taxonomy's top 50 (stacked)** | **.229** | .445 | **.272** | **.221** | **+.113 [+.071, +.156]** | 2 (sketch, judge) |

The stacked system beats the reranked first stage on test by +.038 [+.009, +.071]. Its edge over the taxonomy alone, +.024 [−.009, +.059], is not significant. All-151 numbers include the dev queries; use them only to compare with the paper. Regenerate this table with `python src/summary.py`.

#### Reranker ablations (dev, 50 queries)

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

#### A small model classifies as well as a large one

On the 1,720 problems that both models labeled into the same taxonomy (dev queries, retrieval restricted to those problems):

| Classifier | NDCG@10 | R@100 |
|---|---|---|
| First stage, no taxonomy | .047 | .146 |
| Claude Sonnet 5.5 (picks up to 3 meta-programs from the full list, 20 problems per call) | .072 | .207 |
| **Qwen3-8B (one yes/no probe per meta-program, local)** | **.096** | .202 |

#### What the benchmark's labels look like

- **The gold labels are clusters.** Only 180 of the 3,508 problems are ever gold. Each query's gold set is the other members of its cluster.
- **One cluster dominates.** A single 38-problem cluster covers 36 of the 151 queries: "evaluate a series or integral in closed form via special constants".
- **That cluster is label-incomplete.** The corpus holds many unlabeled problems of exactly the same kind.
- **So the reranker behaves differently by cluster size:**
  - On the smaller clusters the judge separates gold from non-gold well (AUC 0.80–0.88), and stacking lifts dev NDCG@10 from .147 to .201.
  - On the giant cluster the judge is at chance (AUC 0.53–0.57), and stacking lowers dev NDCG@10 from .334 to .220.
- **The simple oracle overstates what's achievable.** Perfectly reordering the taxonomy's top 50 would give .519 on all queries, but most of that headroom sits in the cluster no content-based system can resolve.

## Twitter-Conflict

Code: `src/tw_*.py`, `src/qwen_rerank.py`, `src/final_big_eval.py`.

**Index time**
- **Stance descriptions.** Claude Haiku 4.5 writes a stance description ("gloss") for every one of the 72k tweets, about $12 one-time (`tw_gloss.py`). These are embedded and fused with dense scores on the tweet text.

**Query time**
- **Example tweets.** Sonnet writes example tweets for each query's stance description, which are embedded like corpus tweets (`tw_hyde.py`).
- **Screening.** Qwen3-8B p(yes) screens the top 1,000 locally (`qwen_rerank.py`).
- **Rerank.** Sonnet reranks the top 100 with an "implicit stance" prompt (`tw_rerank.py`).
- **Final order.** Claude Opus 5.5 orders the top 30.

| Twitter, real queries (each row a frozen run) | nDCG@10 | pooled | R@100 | $/query |
|---|---|---|---|---|
| Dense on tweets | .007 | .011 | .050 | 0 |
| + stance descriptions | .015 | .023 | .113 | 0 |
| + Sonnet example tweets | .028 | .038 | .154 | 0.005 |
| + Sonnet rerank, top 100 | .083 | .113 | .154 | 0.036 |
| + Qwen3-8B screens top 1,000 (local), then Sonnet rerank | .127 | .163 | .236 | 0.036 |
| + reranker told the query asks for implicit stance | .169 | .206 | .236 | 0.036 |
| + Opus orders the top 30 | **.198** | **.252** | .236 | 0.055 |

A fixed 110-stance taxonomy (`tw_taxonomy.py`) was too coarse for Twitter (dev nDCG about .02) and was dropped.

## Writing-Style

Code: `src/style_enc.py`, `src/writing_big.py`, `src/synth_writing.py`.

- **First stage.** The frozen LUAR-MUD authorship encoder, the teacher OBLIQ-IR distills from.
- **Rerank.** Sonnet reranks the top 50 with the aligned prompt: same author, judge style, ignore topic.

| Writing-Style | nDCG@10 | R@100 | $/query |
|---|---|---|---|
| LUAR-MUD (real) | .207 | .376 | 0 |
| + aligned Sonnet rerank, top 50 (real) | **.360** | .376 | 0.077 |
| Synthetic: LUAR-MUD | .271 | | |
| Synthetic: + generic "relevance" rerank | .337 | | |
| Synthetic: + aligned rerank | .410 | | |
| Synthetic: LLM style descriptions alone | .015 | | |

## Congress Hearings

Code: `src/congress_*.py`, `src/cascade.py`, `src/synth_congress*.py`.

The posts deliberately misremember details, and each query has one gold passage among 213,650.

- **First run (frozen, .248).**
  - **First stage:** Sonnet rewrites the post as a transcript excerpt. Dense and BM25 run on both the post and the rewrite, fused by RRF.
  - **Rerank:** aligned Sonnet listwise rerank of the top 50.
  - **Result:** the reranker was near its ceiling (R@10 .264 vs R@100 .299), so recall was the bottleneck.
- **Second run: retrieval cascade (frozen config in `results/congress_cascade_FROZEN.md`).**
  - Same first stage, cut at depth 10k.
  - Qwen3-Reranker-0.6B reads the top 5,000.
  - Qwen3-8B p(yes) reads the top 1,000.
  - Sonnet aligned rerank of the top 50.
  - Each local stage reorders by RRF(previous rank, p(yes) rank). The two local stages cost about 3–4 V100-minutes per query and no API.

| Congress, real queries | nDCG@10 | R@10 | R@100 | R@1000 | $/query |
|---|---|---|---|---|---|
| BM25 + dense on posts | .019 | | | | 0 |
| Index-time exchange descriptions (Qwen3-8B, all passages) | .007 | | | | 0 |
| Sonnet rewrite first stage | .166 | .232 | .299 | .406 | 0.008 |
| + Sonnet aligned rerank, top 50 (run 1) | .248 | .264 | .299 | .406 | 0.078 |
| Cascade stage 1: + Reranker-0.6B on top 5,000 | .146 | .177 | .272 | .366 | 0.008 |
| Cascade stage 2: + Qwen3-8B on top 1,000 | .209 | .256 | .331 | .366 | 0.008 |
| + Sonnet aligned rerank, top 50 (run 2) | **.286** | .303 | .331 | .366 | 0.078 |

- **Stage 1 hurt on the real queries.** On the 65 hardest synthetic queries it had lifted R@1000 from .646 to .800. In a post-hoc check on the real queries, it pushed gold further down for 26 of the 27 queries with gold at rank 101–1,000.
- **Where the gain came from:** all of it comes from the 8B stage and Sonnet. Dropping stage 1 is the obvious next configuration, but it has not been run on real queries.

Index-time descriptions failed on Congress. The descriptions say what every hearing exchange has in common ("a member presses an official, who deflects"), so they do not discriminate between passages.

## Diagnostics

- **Representation sufficiency S** (`src/extractability.py`, `extractability/`).
  - **What it measures:** a Sonnet judge's AUC on index-time representations divided by its AUC on full texts, over positive and hard-negative synthetic pairs.
  - **What it predicted:** correctly, that Writing-Style's gain would come from verification (S = .617). Incorrectly, that Congress descriptions would work (S = .997).
  - **Why Congress fooled it:** the pairwise test uses one easy negative, so it cannot detect a representation that is accurate but not discriminative.
- **Recall geometry** (`src/recall_geometry.py`, `results/recall_geometry.txt`). Graph expansion vs a size-matched deeper-ranking control, on the synthetic sets.
- **Generic vs targeted enrichment** (`src/enrich_generic.py`, `src/enrich_eval.py`, `results/enrich_ablation_math.txt`).
- **Larger dense model** (`src/dense8b*.py`). Qwen3-Embedding-8B as a stronger dense baseline on Math.

## Repository layout

| Path | Contents |
|---|---|
| `src/get_data.sh` | Downloads the four tasks into `data/{math,writing,twitter,congress}/` |
| `src/link_synthetic.sh` | Copies the committed synthetic sets into `data/<name>/`, reusing the real corpora |
| `src/common.py` | Data loading and metrics. `OBLIQ_TASK` selects the task (for example `twitter`, `congress_synthq`) |
| `src/baselines.py`, `src/congress_base.py` | BM25 and Qwen3-Embedding-0.6B baselines |
| `src/score.py` | Probe scoring and RRF |
| **Math** | |
| `src/make_probes.py` | Probe-bank generation (Opus 5.5), dedupe and k-means |
| `src/make_sketches.py` | Solution sketches (Sonnet 5.5) |
| `src/qwen_sketch.py` | Solution sketches from Qwen3-8B |
| `src/annotate_hf.py`, `src/annotate.py` | Qwen3-8B probe annotator with prefix KV caching |
| `src/pipeline.sh`, `src/recover.sh`, `src/tax_annotate.sh` | Sharded annotation across GPUs |
| `src/taxonomy.py` | Taxonomy induction, classification and evaluation |
| `src/rerank.py`, `src/rerank2.py`, `src/prf.py` | Reranker experiments |
| `src/math_big.py` | Final Math system (query sketch, first stage, Sonnet rerank) |
| `src/analyze.py`, `src/summary.py` | Loss analysis and the dev/test results table |
| **Twitter** | |
| `src/tw_gloss.py` | Haiku stance descriptions |
| `src/tw_hyde.py` | Sonnet example tweets |
| `src/tw_taxonomy.py` | Stance taxonomy (dropped) |
| `src/tw_implicit.py` | Implicit-only tuning labels |
| `src/tw_rerank.py` | Sonnet/Opus listwise rerankers |
| `src/rerank_explore.py`, `src/screen_explore.py` | Synthetic-set screening and rerank variants |
| **Writing-Style** | |
| `src/style_enc.py` | LUAR-MUD and Style-Embedding retrievers |
| `src/writing_big.py` | Style descriptions and aligned/generic verifiers |
| **Congress** | |
| `src/congress_big.py` | Rewrite first stage, aligned rerank and evaluation |
| `src/congress_desc.py` | Qwen3-8B index-time descriptions |
| `src/cascade.py`, `src/cascade_pilot_eval.py` | Retrieval cascade |
| **Shared** | |
| `src/qwen_rerank.py` | Local Qwen yes/no judge (Qwen3-8B, Qwen3-Reranker) with batched KV reuse |
| `src/synth_*.py` | Builders for the synthetic tuning sets |
| `src/synth_eval.py` | Evaluation on synthetic sets |
| `src/final_eval.py`, `src/final_big_eval.py` | Frozen runs on real queries |
| `src/extractability.py` | Representation sufficiency S |
| `src/recall_geometry.py` | Recall diagnostic |
| `src/enrich_*.py` | Generic-enrichment baseline |
| `src/dense8b*.py` | Qwen3-Embedding-8B baseline |
| `scripts/` | The launch scripts used for the long GPU and batch jobs, kept as run. They hard-code GPU ids and one waits on a PID from our machine; read them as a record of what ran, not as portable scripts |
| `synthetic/` | Queries and qrels of every synthetic tuning set. `congress_synthq/hard_qids.json` is the 65-query cascade pilot subset |
| `probes/`, `sketches/`, `taxonomy/` | Math probe banks, Sonnet sketches, the Opus taxonomy. `taxonomy/taxonomy_twitter.json` is the Twitter stance taxonomy |
| `rerank/` | Math dev/test split and Math reranker grades |
| `extractability/` | S-diagnostic grades, prediction files and their outcomes |
| `results/` | Result tables for every task, frozen-config notes and diagnostics |
| `docs/` | Proposal, progress report and the results page (`results.html`) |

Not committed:
- **Regenerable:** the benchmark data (`get_data.sh`), and the Writing-Style synthetic corpora (`python synth_writing.py`, and again with `--v2`).
- **Large intermediates:** model annotations and descriptions (Twitter glosses, about 1 GB of Congress descriptions), embeddings and score matrices (`runs/`, about 6 GB), cascade p(yes) scores (about 50 MB), the Twitter/Congress/Writing reranker grades, and logs.

## Reproducing

The work was done on 8× V100-32GB (sm_70, CUDA driver ≤ 12.9), with two virtual environments:

- **`.venv`:** torch 2.14.1+cu126, sentence-transformers 6.2.0, bm25s 0.3.15, PyStemmer 3.1.0, anthropic 2.3.0, scikit-learn 1.7.2, numpy 2.2.6. Used for baselines, API calls and scoring.
- **`.venv-vllm`:** torch 2.6.0, transformers 4.51.3. Used for every local Qwen3-8B / Qwen3-Reranker job. vLLM itself fails on V100, so everything uses plain transformers.

Run the scripts from `src/` with `ANTHROPIC_API_KEY` set and `OBLIQ_TASK` naming the task. Scripts that touch real queries refuse to run without `--final`. Every script's docstring gives its usage.

**General flow per task:**
1. `./get_data.sh`, then `./link_synthetic.sh`.
2. `OBLIQ_TASK=<task> python baselines.py`. Use `congress_base.py` for Congress.
3. Build the index-time representation:
   - **Math:** probes, sketches, taxonomy.
   - **Twitter:** `tw_gloss.py`.
   - **Writing-Style:** `style_enc.py`.
   - **Congress:** `congress_base.py embed`.
4. Tune on the synthetic set (`OBLIQ_TASK=<task>_synth...`).
5. Run the frozen configuration once with `--final`. `scripts/final_*.sh` and `scripts/cascade_real*.sh` are the exact launches.

**Original Math pipeline:**



1. `./get_data.sh`
2. `python baselines.py`: BM25 and dense, written to `runs/`.
3. $ `python make_probes.py`: $1.49, Opus 5.5.
4. $ `python make_sketches.py submit`, then `collect`, then `python make_sketches.py queries`: about $25.
5. `./pipeline.sh`: probe annotation of the corpus and the queries, without and with sketches, on GPUs 1–5 (about 6.4 GPU-hours per variant). It then runs `score.py`. As written, it expects the problem-only corpus shards to have been launched by hand; see the comment in the script.
6. $ `python taxonomy.py induce`: $1.64, Opus 5.5.
7. `./tax_annotate.sh`: Qwen3-8B taxonomy classification, 4.9 GPU-hours. Then run `python taxonomy.py eval --split test`.
8. $ `python rerank.py submit --variant sketch`, then `collect` (about $8), and `python rerank2.py run --variant grade-tax --split test` (about $11).
9. `python summary.py`

API spend for this Math pipeline, including every ablation, was about $98.

## Caveats

- **Synthetic tuning sets are easier than the real queries.** Real Congress R@1000 was .406, against .909 on the synthetic set with the same first stage. Choices that win on synthetic queries can lose on real ones (cascade stage 1).
- **Real queries were scored more than once on Twitter (five configurations) and Congress (two).** All runs are reported, but later configurations were chosen knowing earlier real results.
- **Some Math components were designed on a dev split of the real queries,** before the synthetic-tuning protocol was adopted.
- **Dev and test queries come from the same clusters on Math.**
- **Every result is a single run,** so there is no estimate of run-to-run variance from LLM sampling.
- **The main gains need a frontier model at query time.** Local-only systems trail OBLIQ-IR.
- **Novelty is limited.** The components are standard (index-time enrichment, HyDE-style rewriting, RRF, LLM reranking, cascades); part of the gain comes from matching the verifier's prompt to how each task's gold labels were built. The contribution is showing which parts matter on oblique retrieval, and at what cost.
