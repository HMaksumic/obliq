# Probe-Bit Retrieval Progress Report

Oct 28, 2026 · @Vihan Lakshman

On OBLIQ-Bench Math (3,508 problems, 151 queries; find problems that share a query's key insight), probe vectors fused with dense retrieval reach 0.163 NDCG@10. An LLM reranker on top reaches 0.194, against 0.114 for dense embeddings and 0.161 for the benchmark paper's GPT-5.2 agent.

**Probes.** Each problem becomes a vector of answers to 500 yes/no questions about proof moves, such as "Does the solution interchange the order of summation to simplify a double sum?" Claude Opus 5.5 wrote 1,496 candidate probes from 300 sampled problems; we removed near-duplicates and kept one per k-means cluster. Qwen3-8B answers every probe for every problem on local GPUs, taking p(yes) from its Yes/No logits; prefix KV caching keeps the corpus to 6.4 GPU-hours. Each query is itself a problem, so it is annotated the same way and compared by cosine, with no model call at search time. Probes alone score 0.154. Fused with Qwen3-Embedding-0.6B by reciprocal-rank fusion they score 0.163, a gain of +0.048 over dense (95% bootstrap CI +0.031 to +0.067; 57 queries better, 21 worse). The two methods share only about 2 of their top 10 results, so the probes carry a signal the embeddings lack.

**Sketches.** Problem statements rarely reveal the solution method, so Claude Sonnet 5.5 wrote a 120–250-word solution sketch for every problem (about $25 through the Batch API), and we annotated problem plus sketch. Fusion rose to 0.177, but the gain over problem-only was not significant (+0.014, CI −0.007 to +0.034). A loss analysis suggests why more information did not help. The annotator says yes to about 25 probes per problem with near certainty; a typical relevant problem shares only 44% of the query's yeses, and about 320 other problems share as many. Relevant problems are often retrieved but ranked too low: perfectly reordering the fused top 50 would score 0.477.

**Reranking.** Sonnet 5.5 then graded each query's top 50 candidates from 0 to 3 on sharing the query's key insight, in one call per query with the candidates shuffled. With sketches in the prompt this reaches 0.194, a significant +0.031 over the fused first stage (CI +0.009 to +0.055), for about $0.07 per query; without sketches it reaches 0.180. The judge is still weak: it separates relevant from non-relevant candidates with an AUC of only 0.61, and it spends almost no tokens reasoning. Our next step is a judge that states each candidate's key idea before grading it. Two caveats apply. The gold labels look incomplete, since some top "misses" are plainly relevant and the benchmark's pooled labels score every system higher. And the rerank prompt was checked on 5 of the 151 test queries before the full run.

| System | NDCG@10 | Recall@100 | API calls per query |
| --- | --- | --- | --- |
| Dense (Qwen3-Embedding-0.6B) | 0.114 | 0.308 | none |
| Probes + dense | 0.163 | 0.370 | none |
| Probes + dense, with sketches | 0.177 | 0.404 | 1 (sketch) |
| Reranked top 50, with sketches | 0.194 | 0.370 | 2 (sketch, judge) |

Scores use the benchmark's gold labels. Reranking reorders only the top 50, so Recall@100 is unchanged.

**Questions for feedback**

1. Is a reasoning reranker the right next step, or should we improve the probe bank itself?
2. Should we test on a second OBLIQ-Bench task, such as Writing-Style, before refining Math further?
3. Given the incomplete gold labels, should we report pooled-label scores alongside them?

## Matched-input dense baseline update

Nov 1, 2026 · @Hamza Maksumic

The completed [dense control](sketch_control.md) gives both Qwen3-Embedding-0.6B
and OBLIQ-IR the same saved problem-and-solution-sketch inputs as the annotator,
without a reranker or new API calls. On the existing 101-query test split,
sketches raise matched Qwen NDCG@10 from .130 to .154 and OBLIQ-IR from .161
to .194. OBLIQ-IR reaches .451 Recall@100, versus the saved taxonomy reference
of .445. Its NDCG gap to the saved taxonomy fusion (.206) is approximately .012.
The earlier comparison against the small original-input dense baseline
therefore leaves a much smaller advantage over a stronger, equally enriched
dense control.

All rankings have complete query coverage and independently verified metrics.
OBLIQ-IR's sketch gain has a query-bootstrap 95% CI of [+.0049, +.0612], while
the reasoning-group interval [−.0005, +.0574] narrowly includes zero. The
taxonomy's original arrays are missing from this checkout, so its remaining
lead cannot be tested in a paired comparison. The report preserves the full
protocol, model revisions, input hashes and replayable rankings.
