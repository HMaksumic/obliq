# A fine-tuned local judge for same-author retrieval

2026-11-24 · Alain Irakarama

## Summary

The team's Writing-Style system needs Claude Sonnet 5.5 as its judge: LUAR shortlists 50 candidates per query, and Sonnet decides which were written by the query's author. We asked two questions:

1. How large is the gap between a small open model and Sonnet in that role?
2. Can fine-tuning on anonymous text close it?

On 200 AuthBench test queries, scored once after every setting was chosen on dev:

| Judge in the cascade (LUAR top 50) | nDCG@10 [95% CI] | Difference from Sonnet [95% CI] |
| --- | --- | --- |
| LUAR alone, no judge | 0.178 [0.133, 0.224] | |
| Qwen3-8B, untrained | 0.185 [0.139, 0.231] | −0.077 [−0.112, −0.044] |
| **Qwen3-8B, fine-tuned, yes/no** | **0.244** | **−0.018 [−0.045, +0.008]** |
| Qwen3-8B, fine-tuned, ranked by p(yes) | 0.259 [0.206, 0.316] | −0.003 [−0.030, +0.024] |
| Claude Sonnet 5.5, yes/no | 0.262 [0.209, 0.316] | |

- **The gap is real.** Untrained Qwen3-8B adds almost nothing over LUAR alone.
- **Fine-tuning closes most of it.** The training data was 23,192 anonymous same-author pairs from AuthBench's train split, with no arxiv text, no LLM labels and no test authors; the run cost $8.32 on Tinker. Afterwards the judge cannot be distinguished from Sonnet, whether it answers yes/no as Sonnet does or ranks by its confidence.
- **Memorization is not settled here.** Sonnet is nearly perfect on research papers (0 misses, 0.5% false alarms), consistent with Hamza's finding that Claude recognizes OBLIQ authors. But the fine-tuned judge, which saw no research papers in our fine-tuning, is equally strong on them (AUC 0.988). Research papers may simply be easy, so this data cannot separate memorization from ease. Qwen3-8B's own pre-training probably included arxiv too, so it may have memorized some papers as well; we have not tested that.

## Background

**LUAR-MUD** (Rivera-Soto et al., 2021) maps a text to a 512-number "style fingerprint", trained on Reddit so that texts by the same user land close together. It is the free first stage of the Writing-Style system: it ranks every candidate by fingerprint similarity.

**The cascade** has a judge read LUAR's top 50 for each query and decide "same author?". Documents judged yes move to the top. Hamza's feedback loop (robust Rocchio) uses the same judge's verdicts to steer the search between rounds.

**AuthBench** (arXiv 2609.06771) is a public same-author retrieval benchmark: 428k documents by 154k authors, with train, dev and test splits. Every document has an anonymized `author_id`. Each query has 1–2 same-author documents among 21,808 candidates. Hamza's frozen AuthBench evaluation (`src/authbench.py`) uses 200 English test queries; we use the same 200.

## Data

| Split | Use | Queries | Candidates judged | Sources |
| --- | --- | --- | --- | --- |
| train | fine-tuning | 3,000 (of 26,607 eligible) | 23,192 pairs | Gutenberg 868, blogs 782, news 731, Wikisource 429, Amazon 162, StackExchange 28 |
| dev | choosing settings | 150 | 7,500 (LUAR top 50) | news 64, blogs 58, Amazon 18, arxiv 9, Wikisource 1 |
| test | reporting, once | 200 (Hamza's) | 10,000 (LUAR top 50) | news 80, blogs 73, Amazon 28, arxiv 15, StackExchange 4 |

- **Author-disjoint.** No author id appears in two of the three splits (checked: 0 shared).
- **The same query filter** in all three splits (`authbench.build`): English, 11–500 tokens, not social media, a positive in the pool, sampled with seed 0. The dev task is built by `authbench.build` itself, pointed at the dev split.
- **No research papers in training.** The 497 eligible arxiv queries and all arxiv candidates were removed from the train split, so the judge could not learn paper-specific cues from us.
- **Training pairs, per query:**
  - its same-author documents (5,192 positives);
  - 5 hard negatives sampled from LUAR's top 50 non-author documents (15,000), the near misses the judge must reject in the cascade;
  - 1 random English negative (3,000).
- **The negative pool** is the 42,201 English, non-arxiv train candidates.
- **Dev and test pairs are exactly the cascade's candidates.** LUAR's top 50 per query, raw cosine and stable sort (as in `authbench.luar_order`), labelled by gold.

**Only some queries can be helped at all.** LUAR's top 50 contains the gold document for 75 of the 200 test queries and 71 of the 150 dev queries. No judge can help the other queries, so the comparison rests on those 75 positives.

An example training query (a blogger) with three of its candidates:

| Candidate | Label |
| --- | --- |
| "At least, people at the bar seemed much less pretentious than those from New York…" | same author |
| "Once again I'm beginning to get incoherent. The quintessential thing being: go have a daydream in the Bauhaus Archiv." | other author, LUAR's near miss |
| "Testing 1-2-3. Looking forward to making this blog the best it can be!" | other author, LUAR's near miss |

The query itself: "So it seems I'll briefly see Arturo in Vigo. Nils complains that I'm telling the whole world about my personal life…".

## Method

**Prompt** (`src/judge_prompts.py`, `author`): the first two paragraphs of Sonnet's verifier prompt in the feedback loop (`src/verifier.py`), verbatim. They cover judging style, not topic: rhythm, hedging, vocabulary, punctuation and tone. The difference is one candidate per call and a Yes/No answer. Both passages are cut to 3,000 characters, as for Sonnet. Qwen and Sonnet are given the same criterion.

**Score.** p(yes) at the first answer token, the same readout as the team's Qwen judge.

**Fine-tuning** (`src/judge_tinker.py --task author`): LoRA rank 32 on Qwen3-8B through Tinker.
- Cross-entropy on the answer token only.
- Classes weighted equally.
- Adam, batch 32, one epoch, linear decay.

**Sonnet.** Hamza's frozen AuthBench run (`authbench.py run --final`), rerun unchanged through OpenRouter (`--backend openrouter`; Hamza used `prime`, with the same model, prompt and effort). Its cascade arm judges exactly the LUAR top 50, 25 per call, so every test pair has a Sonnet verdict.

**Comparison** (`src/judge_author_eval.py`). The cascade's nDCG@10 is the top 50 reordered by the judge, the rest in LUAR order:
- **Sonnet:** its "yes" documents first, each block in LUAR order.
- **Qwen, yes/no:** the same ordering, with yes meaning p(yes) ≥ 0.8.
- **Qwen, ranked:** sorted by p(yes).

Confidence intervals come from a paired bootstrap over queries (2,000 resamples).

## Results

### 1. The gap before training

Untrained Qwen3-8B on the 10,000 test candidates:

| Test queries | LUAR alone | Sonnet | Untrained Qwen (ranked) | Qwen − Sonnet |
| --- | --- | --- | --- | --- |
| All (200) | 0.178 | 0.262 | 0.185 | −0.077 [−0.112, −0.044] |
| Anonymous, not arxiv (185) | 0.167 | 0.226 | 0.154 | −0.072 [−0.108, −0.038] |
| arxiv (15) | 0.306 | 0.709 | 0.566 | −0.143 [−0.310, +0.000] |

How each judge errs:
- **Untrained Qwen** ranks the candidates with AUC 0.828. At Sonnet's false-alarm rate it misses 45% of same-author documents on anonymous text, against Sonnet's 16%.
- **Untrained Qwen is also badly calibrated.** It almost never says yes: mean p(yes) is 0.12 on true pairs and 0.01 on false ones.

### 2. Choosing the learning rate on dev

Pilots trained on 3,000 of the training pairs and were scored on dev only:

| Dev, 150 queries | AUC | Cascade nDCG@10 |
| --- | --- | --- |
| LUAR alone | — | 0.212 |
| Untrained | 0.831 | 0.240 |
| lr 5e-5 | 0.807 | 0.210 |
| lr 1e-4 | 0.844 | 0.252 |
| lr 2e-4 | 0.855 | 0.273 |
| lr 4e-4 | 0.879 | 0.274 |

- **We kept 2e-4.** It ties 4e-4 on the cascade metric, and the full run takes 7.7× more steps, which makes a larger step riskier. On Twitter, 7.5e-4 diverged.
- **The full run:** 23,192 pairs, 725 steps, 8.4M tokens, 59 minutes. The training loss was stable: no value above 1.05 after step 5, and a mean of 0.45 over the last 50 steps.
- **On dev** it reached AUC 0.904 and a cascade nDCG@10 of 0.294.
- **The yes/no threshold** was the p(yes) cut with the best binarized cascade score on dev: 0.7 gave 0.288, **0.8 gave 0.289**, 0.9 gave 0.256.

Test was scored only after all of these choices were frozen.

### 3. Test: fine-tuned vs Sonnet

| Test queries | Sonnet | Fine-tuned, yes/no | Difference | Fine-tuned, ranked | Difference |
| --- | --- | --- | --- | --- | --- |
| All (200) | 0.262 | 0.244 | −0.018 [−0.045, +0.008] | 0.259 | −0.003 [−0.030, +0.024] |
| Anonymous (185) | 0.226 | 0.207 | −0.018 [−0.048, +0.011] | 0.226 | +0.000 [−0.027, +0.028] |
| arxiv (15) | 0.709 | 0.695 | −0.013 [−0.114, +0.074] | 0.666 | −0.043 [−0.153, +0.049] |

By source, ranked by p(yes), against Sonnet:

| Source | Queries | Untrained − Sonnet | Fine-tuned − Sonnet |
| --- | --- | --- | --- |
| News (babel_briefings) | 80 | −0.063 [−0.122, −0.007] | **+0.048 [+0.013, +0.086]** |
| Amazon reviews | 28 | −0.051 [−0.116, −0.002] | −0.001 [−0.083, +0.095] |
| Blogs (blog_authorship) | 73 | −0.089 [−0.158, −0.032] | **−0.052 [−0.096, −0.014]** |

The two judges' yes/no verdicts on the test candidates:

| | Misses gold | False alarms | Precision of "yes" |
| --- | --- | --- | --- |
| Sonnet | 13.3% | 10.8% | 5.7% |
| Fine-tuned Qwen, p(yes) ≥ 0.8 | 49.3% | 0.9% | 29.2% |

- **The fine-tuned judge ranks much better than before.** AUC rose from 0.828 to 0.932. At Sonnet's false-alarm rate it misses 21% of gold, against 43% untrained and Sonnet's 13%.
- **It beats Sonnet on news and still trails it on blogs.**
- **Its yes/no verdicts are cautious and precise, the opposite of Sonnet's.** Hamza's verifier-curve simulation (`results/verifier_curve.md`) found that false alarms hurt the feedback loop much more than misses. That suggests this judge may suit the loop, but it has not been run there yet.

### 4. What this says about memorization

On research papers Sonnet's verdicts are close to perfect:

| arxiv test candidates | Misses | False alarms | Precision |
| --- | --- | --- | --- |
| Sonnet | 0.0% | 0.5% | 73.3% |
| Sonnet on anonymous text, for comparison | 15.6% | 11.6% | 4.8% |

That fits the memorization hypothesis, but the fine-tuned judge argues against reading it that way. It saw no research papers in our fine-tuning, yet scores AUC 0.988 on them, and its cascade score is not significantly different from Sonnet's (0.695 vs 0.709, yes/no). The untrained model's AUC also rises from 0.82 on anonymous text to 0.92 on papers.

One likely reason is that one author's papers share topic, terminology and formatting, which any trained judge can match. Another is that Qwen3-8B was itself pre-trained on web text that probably includes arxiv, so it may recognize some papers too. A quick check would be Hamza's test applied to Qwen: ask it to name the author from the query text. On AuthBench's 15 arxiv queries, memorization cannot be told apart from ease.

A cleaner test is OBLIQ Writing itself: 512 research-paper queries whose authors Claude can sometimes name. Compare Sonnet with this judge there, and with Sonnet given the passages with distinctive terms masked.

### 5. Reproducing Hamza's AuthBench run

Rerunning the frozen pipeline ($8.18) reproduces his numbers:

| nDCG@10 | Hamza's run | Rerun |
| --- | --- | --- |
| LUAR alone | 0.178 | 0.178 |
| Cascade | 0.257 | 0.258 |
| Robust Rocchio | 0.286 | 0.289 |
| Robust − cascade | +0.029 [−0.003, +0.061] | +0.031 [+0.002, +0.061] |

The robust-vs-cascade gap was not significant in his run and barely significant in the rerun, with nearly the same point estimate. Run-to-run variation in Sonnet's verdicts is enough to flip that call, so it should be reported as borderline.

## Caveats

- **Few reachable queries.** Only 75 test queries have their gold document in LUAR's top 50, so the intervals are wide, and on arxiv (15 queries) very wide.
- **Different judging formats.** Sonnet judges 25 candidates per call, seeing them side by side, and answers yes/no. Qwen judges one at a time and gives a probability. We report Qwen both as yes/no (the like-for-like comparison) and ranked.
- **Two small mismatches with Hamza's reported numbers:**
  - Our cascade ordering for Sonnet gives 0.262, against 0.258 from `authbench.py report`. The difference is in the order within the "yes" block. All comparisons above use the same ordering rule for both judges.
  - The Sonnet run used OpenRouter, not Prime Intellect's gateway. The model, prompt and effort are the same.
- **One training run, one seed.**
- **Not yet shown:** the fine-tuned judge inside the feedback loop, or on OBLIQ Writing.

## Next steps

1. **Into the loop.** Use the fine-tuned judge as the verifier in robust Rocchio on AuthBench:
   - measure its miss and false-alarm rates on the cascade's candidates (done above: 49% and 0.9%);
   - write down the score Hamza's verifier curve predicts **before** running;
   - then run it. This would be the first feedback-loop result with no paid model at query time.
2. **OBLIQ Writing.** Compare Sonnet with the fine-tuned judge on research-paper authorship, where memorization is plausible.
3. **Model size.** Use the same recipe on Qwen3.5-4B and Qwen3.5-9B.

## Cost

| Item | Cost |
| --- | --- |
| Tinker: 4 pilots, the full run, and scoring dev and test (about 34M tokens) | $8.32 |
| OpenRouter: rerun of Hamza's AuthBench pipeline with Sonnet (1,286 calls) | $8.18 |
| Local M3 Pro: LUAR embeddings for 85k documents | about 35 minutes, free |

## Reproducing

```bash
# AuthBench raw splits at authbench.REVISION into data/authbench_raw/{train,dev,test}/
uv venv -p 3.12 .venv-qac && VIRTUAL_ENV=.venv-qac uv pip install -r requirements.txt   # Hamza's pinned env
cd src
OBLIQ_TASK=authbench_en ../.venv-qac/bin/python authbench.py build
OBLIQ_TASK=authbench_en ../.venv-qac/bin/python embed.py luar style
../.venv-qac/bin/python judge_author_data.py dev-build
../.venv-qac/bin/python judge_author_data.py train-build --queries 3000
OBLIQ_TASK=authbench_dev   ../.venv-qac/bin/python embed.py luar
OBLIQ_TASK=authbench_train ../.venv-qac/bin/python embed.py luar
../.venv-qac/bin/python judge_author_data.py pairs --task authbench_en --split test
../.venv-qac/bin/python judge_author_data.py pairs --task authbench_dev --split dev
../.venv-qac/bin/python judge_author_data.py train-pairs
# Sonnet (OPENROUTER_API_KEY):
OBLIQ_TASK=authbench_en ../.venv-qac/bin/python authbench.py run --final --backend openrouter --max-usd 9
# Qwen on Tinker (TINKER_API_KEY), in the .venv-tinker env from docs/judge_finetune.md:
python judge_tinker.py --task author score --split test --tag base8b_test
python judge_tinker.py --task author train --train-split train --name au8b_full_lr2e-4 --lr 2e-4
python judge_tinker.py --task author score --ckpt au8b_full_lr2e-4 --split test --tag au8b_full_lr2e-4_test
python judge_author_eval.py --split test --qwen base8b_test au8b_full_lr2e-4_test --sonnet ../runs/authbench_en/verdicts.jsonl
```

| Path | Contents |
| --- | --- |
| `src/judge_author_data.py` | Dev and train task builders; cascade-candidate pairs; training pairs |
| `src/judge_prompts.py` | The Twitter and authorship judge prompts |
| `src/judge_tinker.py` | LoRA training and p(yes) scoring on Tinker (`--task author`) |
| `src/judge_author_eval.py` | Qwen vs Sonnet on the cascade's candidates, by source |
| `judge_author/` | Per-pair scores, `results.jsonl`, each run's config, loss log and checkpoint path |
| `judge_author/pairs_{train,dev,test}_ids.tsv` | The exact pairs (query, document, label, kind, source, LUAR rank). The full `pairs_*.jsonl` with texts are not committed; `judge_author_data.py` regenerates them |
| `judge_author/sonnet_test_verdicts.tsv` | Sonnet's verdict on each of the 10,000 test pairs, from the rerun's cache (`runs/` is not committed) |
| `results/authbench_rerun_openrouter.txt` | Report of the rerun of Hamza's frozen AuthBench pipeline |
