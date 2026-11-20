# Dense retrieval with the same solution sketches

Nov 1, 2026 · @Hamza Maksumic

This experiment tests whether dense retrieval benefits from the same saved
problem-and-sketch texts used by the probe and taxonomy annotator. It generates
no new sketches and uses no reranker or paid API.

## Results

Completed November 2, 2026. Giving OBLIQ-IR the saved sketches raises its test
NDCG@10 from .161235 to .193684. The repository's saved taxonomy fusion scores
.206, leaving an approximately .012 gap. Sketch-enriched OBLIQ-IR's test
Recall@100 is .450976, slightly above the saved taxonomy reference of .445.
The earlier comparison with the small original-input Qwen baseline therefore
substantially overstated the advantage over a strong, equally enriched dense
control. These results do not establish a statistically reliable residual
taxonomy advantage: its original feature and ranking arrays are unavailable.

All rows below are fresh dense runs, without reranking. Gold metrics use the
existing 101-query test split; all-query numbers also include the 50 dev queries.

| Encoder | Input | All-151 NDCG@10 | Test NDCG@10 | Test Recall@100 |
|---|---|---:|---:|---:|
| Qwen3-Embedding-0.6B | Original baseline | .115320 | .116815 | .306190 |
| Qwen3-Embedding-0.6B | Matched problem only | .122759 | .129642 | .325223 |
| Qwen3-Embedding-0.6B | Matched problem + sketch | .148525 | .153690 | .397374 |
| OBLIQ-IR-3B LoRA | Original baseline | .139181 | .144771 | .406823 |
| OBLIQ-IR-3B LoRA | Matched problem only | .152205 | .161235 | .395229 |
| OBLIQ-IR-3B LoRA | Matched problem + sketch | .188102 | .193684 | .450976 |

The primary paired test comparison is sketch versus matched problem only:

| Encoder | Mean NDCG gain | Query bootstrap 95% CI | Reasoning-group bootstrap 95% CI | Queries improved / worsened / tied |
|---|---:|---|---|---|
| Qwen | +.024048 | [+.004906, +.044714] | [+.001526, +.041114] | 32 / 22 / 47 |
| OBLIQ-IR | +.032448 | [+.004866, +.061185] | [−.000539, +.057393] | 42 / 17 / 42 |

Both query bootstrap intervals are positive. OBLIQ-IR's group interval narrowly
includes zero, so its gain is less certain when accounting for related queries.
There are 27 gold-plus-source groups in test. Giving every group equal weight
instead of every query changes Qwen's problem/sketch NDCG from .101632 to
.119325, and OBLIQ-IR's from .110859 to .120769. The gains remain positive but
are smaller, especially for OBLIQ-IR. Group resampling does not remove overlap
between dev and test groups or evaluate generalization to unseen groups.

The fixed secondary original-baseline + sketch RRF analysis scores .139348
test NDCG for Qwen and .167391 for OBLIQ-IR, both below sketch-only retrieval.
It provides no improvement here. All six primary and two secondary rankings
are included in the archive.

The saved local problem-only probes + dense reference is .165 test NDCG;
the saved sketch-based probes + dense reference is .185. Sketch-enriched
OBLIQ-IR scores above both and approaches taxonomy fusion (.206). These are
descriptive comparisons with historical summaries, not paired tests or fresh
reconstructions. The stacked .229 result also uses an LLM reranker and is a
different retrieval stage.

No matched problem or sketch input is token-truncated in either encoder.
The longest sketch inputs are 1,980/1,616 document/query tokens for Qwen and
1,993/1,584 for OBLIQ-IR. Final validation checked all eight ordered runs for
151 queries, 100 distinct allowed documents per query, and independent gold
and pooled NDCG/recall parity with `trec_eval` (maximum error 2.22e-16). All
eight input-file hashes, twelve embedding-input hashes, finite unit vectors,
six score matrices and the archive checksum passed validation.

The remaining research question is whether the taxonomy adds a repeatable gain
over the .194 dense control, after matching query-sketch and reranking budgets.
Recovering the original annotation/ranking arrays is needed for a paired
comparison. A split with disjoint reasoning groups would then address the
separate generalization question. This experiment does not measure variation
from generating new sketches or rebuilding the taxonomy.

## Protocol and reproduction

The encoders are Qwen3-Embedding-0.6B and the unmerged OBLIQ-IR-3B LoRA
adapter on its NVIDIA base. Checkpoint revisions are pinned in
`src/dense_sketch_control.py`. Models run sequentially on the local Apple M2 Pro
Metal GPU, both in fp16. This is a different hardware/software environment from
the original NVIDIA experiments. An initial OBLIQ-IR bf16 attempt was stopped
before producing benchmark scores: a local arithmetic check measured .0381 s
per bf16 matrix multiplication versus .00956 s in fp16. Its partial embeddings
are isolated by dtype and do not contribute to the fp16 results.

Each encoder receives three fixed input variants:

| Variant | Documents | Queries | Purpose |
|---|---|---|---|
| `baseline` | Original problem text | Original benchmark query wrapper | Check the existing dense baseline recipe |
| `problem` | Annotator's `Problem:` text, without sketch | Same format, with query wrapper removed | Control for formatting and unwrapping |
| `sketch` | Exact saved annotator problem + sketch text | Exact saved annotator problem + query sketch text | Test equal underlying solution information |

`problem` and `sketch` use the existing `annotate.doc_text` helper. Four corpus
problems have no saved sketch and fall back to the problem alone, matching the
annotator. Every query has a saved sketch. Dense model prefixes remain native:
the saved Qwen query prompt, and OBLIQ-IR's `query: ` / `passage: ` prefixes.
No problem reaches the helper's 6,000-character limit (maximum 2,385 corpus
characters and 2,088 query characters), so that limit removes no problem text.

For the matched `problem`/`sketch` comparison, both queries and documents have an
8,192-token cap. This cap was chosen before scoring to retain the full supplied
texts. The original OBLIQ-IR baseline recipe retains its 512-query/1,024-document
caps; Qwen's baseline uses its 32,768-token context. Truncation counts are recorded
for each run so changes in input coverage remain visible.

All runs use the same 3,508 problems, 151 queries, gold and pooled qrels, one
excluded source per query, and existing 50-dev/101-test split. Exclusions are
applied before filling 100 allowed results. Ranking uses cosine similarity of
normalized embeddings with float32 score accumulation. No variant is selected
or tuned using test labels.

The primary comparison is `sketch` versus `problem` within each encoder, before
reranking. Report NDCG@10 and Recall@100 on all/dev/test queries, and paired test
NDCG differences with both query bootstrap and reasoning-group bootstrap
intervals (10,000 resamples, seed 0). Ordered runs are checked against `trec_eval`.

A fixed secondary analysis also fuses each model's original baseline and sketch
rankings using the project's existing RRF k=60. This was added after the Qwen
primary run completed; it uses no selected weights or additional model calls.
It is reported separately from the matched-text primary comparison.

Outputs are `results/sketch_control.json` for metrics and provenance, and
`runs/sketch_control/` for resumable embeddings, score matrices, rankings and
logs. `results/sketch_control_runs.json.gz` preserves ordered top-100 results
for every finished primary run and the secondary fusions, so their metrics can
be replayed without model weights. The repository's probe/taxonomy scores remain saved reference results:
their missing feature matrices prevent fresh reconstruction and paired testing
against them in this experiment.

```bash
python3.11 -m venv .venv-sketch-control
.venv-sketch-control/bin/python -m pip install -r requirements-sketch-control.txt
.venv-sketch-control/bin/python src/dense_sketch_control.py --models qwen
.venv-sketch-control/bin/python src/dense_sketch_control.py --models obliq \
  --obliq-dtype float16 --batch-size 16 --token-budget 8192
.venv-sketch-control/bin/python src/summarize_sketch_control.py
```

The first run downloads public checkpoint files into `.hf/`. Interrupted encoding
resumes from completed embedding rows. `--models qwen` or `--models obliq` runs
one encoder; `--smoke` checks two examples without running the benchmark.
Selected-mode reruns preserve compatible completed variants and recompute the
paired comparison from the saved rankings. Changed inputs, caps or model
precision require rerunning the affected variants. The summarizer requires
both models and all three variants before replacing its published archive.

Replay the archived all-query scores using only the benchmark files and Python:

```bash
PYTHONPATH=src python3 - <<'PY'
import gzip, json
from common import evaluate
with gzip.open("results/sketch_control_runs.json.gz", "rt") as source:
    runs = json.load(source)
for name, run in runs.items():
    print(name, evaluate(run))
PY
```

Encoding times record the work performed in the current invocation and may
exclude resumed rows. They are not used as an end-to-end latency comparison.

Qwen used a batch-size limit of 8 and a padded-token budget of 4,096;
OBLIQ-IR used 16 and 8,192. Batches shrink for longer inputs. The MPS memory
watermark settings in the result JSON describe the latest OBLIQ-IR invocation;
the completed Qwen run used the original MPS defaults. These settings manage
memory rather than change the supplied text or retrieval scores.

## Baseline calibration

The fresh original-input Qwen baseline scores .115320 NDCG@10 on all 151
queries and .116815 on test, close to the saved .114/.117 reference. The fresh
OBLIQ-IR adapter scores .139181 on all queries and .144771 on test. The released
OBLIQ-IR rankings replay at .140257/.142796. This is approximate checkpoint
calibration, with different precision, hardware and library versions; it is
not an exact regeneration of the released ranking.

Formatting and unwrapping also matter. OBLIQ-IR's matched problem-only input
scores .161235 on test, versus .144771 with the original query wrapper. The
matched control also raises the query cap: one original-wrapper query exceeds
512 tokens, while no problem-only input is truncated. Thus the full difference
between these two variants cannot be attributed to unwrapping alone. The
primary sketch comparison uses the matched control, with the same cap and
formatting on both sides.
