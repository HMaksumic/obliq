# Math baseline reproduction audit

Nov 1, 2026 · @Hamza Maksumic

Investigated on October 31, 2026. The repository's BM25 result reproduces. It uses a different lexical configuration from the paper. The Math data and evaluation formulas check out, and replaying OBLIQ-IR's released rankings recovers its published dense and reranked scores. The original paper's exact BM25 score and this repository's small dense-baseline difference remain unresolved.

The [machine-readable results](../results/reproduction_audit.json) include all configurations, dev/test metrics, package versions, source URLs and SHA-256 hashes. The [CPU-only audit runner](../src/audit_reproduction.py) downloads pinned inputs into `runs/reproduction_audit/inputs/`, which is ignored by git. Existing experiment scores and annotations are left untouched.

**Data drift was ruled out for the public Math files.**

Compared all five files consumed by `common.py` between the [initial dataset upload](https://huggingface.co/datasets/dianetc/OBLIQ-Bench/tree/4d91ce18fa53c95e0271186572cace90b8ccce0d/analogues/math) and [the current revision](https://huggingface.co/datasets/dianetc/OBLIQ-Bench/tree/4ebee29f68ceeb62ca00bd73d5478acdd3cd7764/analogues/math). Corpus, queries, gold qrels, pooled qrels and exclusion lists are byte-for-byte identical.

- Corpus: 3,508 unique problems; queries: 151 unique IDs.
- Gold: 2,044 query/document pairs; pooled: 2,157. Every label has relevance 2.
- Pooled qrels preserve every gold pair and its grade.
- Each query excludes exactly one document. Its unwrapped problem text matches that document's text. No excluded document is gold-relevant for that query.
- All query IDs and relevant document IDs resolve. The repository's 50 dev and 101 test queries are disjoint and cover all 151 queries.

These checks establish the state of the public release. The original runs did not commit input hashes, so there is no historical local snapshot to compare against directly.

**The repository's BM25 row is a separate baseline configuration.**

The original OBLIQ-Bench paper, section 5 and Table 3, specifies default `rank_bm25` and reports Math gold NDCG@10 = .022 and Recall@100 = .088. It does not specify its complete tokenizer/preprocessing pipeline. No original BM25 harness or rankings were found in the linked benchmark release during this investigation.

The linked OBLIQ-IR repository was also checked at its current revision and initial commit. Its [BM25 script](https://github.com/DataScienceUIBK/obliq-ir/blob/d67853c763e8b0a57a0ae1ea28f267bb5bf58767/data_gen/mine_hard_negatives_fast.py) mines hard negatives for synthetic training queries using BM25S; it does not evaluate the original benchmark queries or reconstruct the inherited .022 baseline. Its historical `verify_paper_numbers.py` checks OBLIQ-IR's own dense and reranker runs, with no BM25 reference run.

`src/baselines.py` uses BM25S 0.3.15 with its default Lucene scorer, k1=1.5, b=.75, float32, lowercased regex tokens (`\b\w\w+\b`), English stopword removal and Snowball stemming. It searches with the full query wrapper. Exclusions are removed before selecting 100 allowed results. The original script was executed with `--no-dense` and reproduced the committed .059/.191 result.

Controlled comparisons below use the same 151 queries, qrels, document order, full query text, exclusions and metric implementation:

| Configuration | Gold NDCG@10 | Gold Recall@100 |
|---|---:|---:|
| Original paper's reported BM25 | .022 | .088 |
| Repository BM25S/Lucene, exact rerun | .059444 | .191223 |
| `rank_bm25.BM25Okapi`, case-sensitive `str.split()` | .027376 | .088646 |
| `rank_bm25.BM25Okapi`, repository's processed tokens | .055838 | .188652 |
| Repository BM25S, stemming disabled | .064597 | .182979 |

Changing preprocessing while keeping `rank_bm25` increases NDCG by .028462. Changing the scorer while keeping the repository's processed tokens increases it by .003606. This isolates preprocessing as the larger contributor to the difference between those local configurations. Stemming alone does not explain the gap: removing it improves NDCG while slightly lowering recall.

Whitespace splitting also matters: `split(" ")` retains newlines inside tokens and produces .019435/.079121; `str.split()` splits all whitespace and produces .027376/.088646. Both are plausible interpretations of an unspecified tokenization recipe. `rank_bm25` itself does not supply a default text preprocessing pipeline; see its [official usage documentation](https://github.com/dorianbrown/rank_bm25#usage).

Query unwrapping changes scores too. For `rank_bm25` with `str.split()`, problem-only queries score .046090/.148849; the repository's BM25S configuration scores .067741/.218438 with problem-only queries. The checked-in baseline uses the full query, so unwrapping is not responsible for its saved .059 score.

As a diagnostic, omitting exclusions with case-sensitive `str.split()` lowers NDCG to .021372, near the paper's .022. This does not recover the full published metric panel and does not establish that the paper omitted masking. The exact .022 remains unverified. The audit also evaluates reverse-argsort tie handling; changing that convention does not resolve the NDCG discrepancy in these configurations.

These are diagnostic comparisons over all queries, not a new held-out selection of the best BM25 variant. No experimental system was retuned or replaced using these results.

**The metrics agree with an independent evaluator.**

The audit compares `common.ndcg` and `common.recall` against `pytrec-eval-terrier`/`trec_eval` for every query in every controlled run and both qrels sets. Differences are at floating-point precision. It assigns strictly decreasing synthetic scores to ordered IDs so that rounded released model scores cannot introduce new tie-breaking differences.

All Math qrels have grade 2, so the repository's exponential gain and `trec_eval`'s linear gain give the same normalized NDCG on this dataset. This check is specific to the current labels; it does not establish equivalence for arbitrary graded qrels. Pooled-only evaluation and OBLIQ-IR's union-of-gold-and-pooled evaluation also agree here because pooled labels already contain all gold labels.

`common.evaluate` averages only query IDs present in the supplied run. That can hide missing queries in a partial run. The audit requires complete coverage; all released Math references and the main saved grade artifacts cover 151 queries.

**OBLIQ-IR's raw Math rankings reproduce the paper.**

Re-scored ordered IDs from the [released runs](https://huggingface.co/datasets/DataScience-UIBK/OBLIQ-IR-Data/tree/538b115c62cb94dcff516ed0919380547250a352/data/runs), using this repository's evaluator and exclusions:

| Released run | Gold NDCG@10 | Pooled NDCG@10 | Gold Recall@100 |
|---|---:|---:|---:|
| Dense, `obliq_ir_dense/math.jsonl` | .140257 | .178137 | .406786 |
| TourRank, `obliq_ir_tourrank/math.jsonl` | .171276 | .215494 | .406786 |

These round to Table 2's dense .140/.178 and full .171/.215. The reranked and dense files contain the same 100 raw candidates for every query.

There is an upstream artifact naming/content inconsistency: [the released `obliq_ir_dense.json` summary](https://huggingface.co/datasets/DataScience-UIBK/OBLIQ-IR-Data/blob/538b115c62cb94dcff516ed0919380547250a352/data/results/obliq_ir_dense.json) stores the TourRank Math metrics (.171276/.215494), whereas the actual dense ranking scores .140257/.178137. Its Math entry equals the entry in `obliq_ir_tourrank.json`. Use re-scored raw rankings to distinguish the systems.

There are two smaller comparison traps:

- The upstream [retrieval code](https://github.com/DataScienceUIBK/obliq-ir/blob/d67853c763e8b0a57a0ae1ea28f267bb5bf58767/rerank/save_topk.py) selects 100 candidates before the [evaluator](https://github.com/DataScienceUIBK/obliq-ir/blob/d67853c763e8b0a57a0ae1ea28f267bb5bf58767/rerank/eval_rerank.py) applies exclusions. Every released Math top-100 loses its source document and leaves 99 allowed candidates. This repository's `common.rank` fills 100 allowed slots. This can affect Recall@100; it does not change NDCG@10 when all needed ranks are present.
- The separately released top-1000 dense run is not simply a longer copy of the top-100 run. Only 93/151 raw top-10 lists and 67/151 raw top-100 sets agree, and stored similarity scores differ. Replaying it gives NDCG@10 .138445 and Recall@100 .408879, compared with .140257/.406786 above. Treat it as a separate encoding/retrieval run when interpreting differences; the artifacts do not establish their cause.

Applying the repository's existing split to the released top-100 references gives a like-for-like descriptive comparison:

| System | All 151 NDCG@10 | Dev 50 NDCG@10 | Test 101 NDCG@10 | Test Recall@100 |
|---|---:|---:|---:|---:|
| OBLIQ-IR dense, replayed | .140257 | .135126 | .142796 | .417385 |
| OBLIQ-IR + TourRank, replayed | .171276 | .149606 | .182004 | .417385 |
| Repository taxonomy fusion, saved summary | .200 | .188 | .206 | .445 |
| Repository stacked reranker, saved summary | .221 | .205 | .229 | .445 |

The last two rows remain saved results, not regenerated results. The .229 test figure should be compared to .182004 on the same test IDs, rather than to the upstream all-151 .171276. No paired significance claim against OBLIQ-IR is made because this checkout lacks the local first-stage arrays needed to reconstruct its final per-query rankings.

**Some model-generation settings remain underspecified or inconsistent.**

- Local Qwen3-Embedding-0.6B: the saved all-query scores are .114 NDCG/.308 Recall versus the original paper's .116/.309. The repository uses fp16, normalized embeddings and `prompt_name="query"`, but does not pin the model revision. The paper does not provide enough corresponding settings or baseline rankings to isolate this small difference. The dense model was not regenerated in this CPU audit.
- OBLIQ-IR: paper section 3.3 describes per-task instruction prefixes, while its [released README](https://github.com/DataScienceUIBK/obliq-ir/tree/d67853c763e8b0a57a0ae1ea28f267bb5bf58767#-use-the-model) explicitly says to use only `query: ` and `passage: ` and avoid task-instruction prefixes. The [training code](https://github.com/DataScienceUIBK/obliq-ir/blob/d67853c763e8b0a57a0ae1ea28f267bb5bf58767/train/train_obliq_llama_lora.py) selects `query[1]` and discards the task instruction in `query[0]`; retrieval also uses only the generic prefixes. The paper specifies 256 evaluation query tokens, whereas the script defaults to 512. Historical release notes provide a specific adapter reproduction recipe, described below; the manuscript/code discrepancy remains.
- The local taxonomy launcher calls `annotate_hf.py` without `--no-sketch`, including for queries. The annotator therefore reads model-generated query sketches. The README's zero-API-per-query characterization needs a measured no-query-sketch taxonomy run, or an explicit accounting of sketch generation. The missing annotation metadata prevents confirming which settings produced the historical taxonomy arrays.
- The local pipeline waits for hand-launched no-sketch corpus shards, assumes specific GPU IDs and virtual environments, and writes logs into a directory it does not create. It is not a fresh-checkout one-command reproduction. `summary.py` also expects `src/` as its working directory.

**Historical release notes identify an adapter reproduction recipe.**

The initial OBLIQ-IR commit (`d16b8b78edc14bf7e1a40402414d35fc1357cd9f`) contains [TESTING.md](https://github.com/DataScienceUIBK/obliq-ir/blob/d16b8b78edc14bf7e1a40402414d35fc1357cd9f/TESTING.md) and [REPRODUCE.md](https://github.com/DataScienceUIBK/obliq-ir/blob/d16b8b78edc14bf7e1a40402414d35fc1357cd9f/REPRODUCE.md), which are absent from the current branch. TESTING.md reports that `DataScience-UIBK/OBLIQ-IR-3B-LoRA` reproduces Math NDCG@10 .1402566066 with identical top-100 rankings and cosine scores. It reports .1406731114 for the merged `OBLIQ-IR-3B` checkpoint, attributing the difference to lossy bf16 adapter merging. Those are upstream checkpoint-test claims; this audit independently verifies the released raw rankings, not those checkpoint-generation tests.

The documented command uses the adapter, document batch size 16, document cap 1024 and the script's default query cap 512. Making the implicit query setting explicit gives:

```bash
python rerank/save_topk.py \
  --model_path DataScience-UIBK/OBLIQ-IR-3B-LoRA \
  --out_dir work/run_lora --obliq_root work/obliq_local --tasks math \
  --doc_batch_size 16 --max_doc_tokens 1024 --max_query_tokens 512
```

This is a better starting point for checkpoint regeneration than the merged-model quickstart. The adapter/merged distinction concerns OBLIQ-IR; it does not explain the separate Qwen3-Embedding-0.6B .114-versus-.116 discrepancy in this repository.

The 151-query main grade artifacts each contain 50 candidates per query and no excluded source documents. They are sufficient to audit coverage, but grades alone do not recover the original first-stage ordering used to break grade ties. The missing probe matrices, taxonomy matrices and dense score matrix therefore prevent recomputing the repository's .200/.221 and .206/.229 figures from this checkout.

**Re-run the audit.** Use Python 3.11, which was tested on Apple Silicon:

```bash
python3.11 -m venv .venv-audit
.venv-audit/bin/python -m pip install -r requirements-audit.txt
.venv-audit/bin/python src/audit_reproduction.py --download
```

After the first download, omit `--download` to run offline. `--cache` and `--out` can relocate inputs and results. The script checks per-query metric parity, query/label coverage and exclusions, records all package versions and hashes, and regenerates the numerical evidence above. It does not launch GPU jobs or paid API calls.

To close the remaining questions, obtain the original BM25 preprocessing code and rankings; recover the repository's annotation/dense arrays with their run metadata; and regenerate the local dense baseline with pinned model and tokenizer revisions. Until then, label the lexical baseline as BM25S/Lucene and distinguish raw-run replays from saved summaries.
