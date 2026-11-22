# Probe-Bit Index for Oblique Retrieval

Oct 27, 2026 · @Vihan Lakshman

## The idea

Index every document as its answers to a few thousand yes/no questions, then retrieve by matching a query to the right questions. Each question (a "probe") is plain English: "Is the stance implied rather than stated?", "Does the solution argue by an extremal element?", "Does the assistant contradict an earlier turn?". A small LLM answers every probe for every document offline. The result is a sparse matrix where every column is a readable sentence.

At query time, one LLM call maps the query to a weighted handful of probes. The score is a sparse dot product, so per-query cost is one LLM call plus an inverted-index lookup. That stays inside OBLIQ-Bench's efficiency budget.

**Hypothesis.** OBLIQ-Bench shows that an LLM can recognize oblique relevance when it reads one document, but nothing scalable surfaces those documents. If oblique relevance breaks down into a modest set of latent attributes, you can move a query-agnostic slice of that verification to index time and recover much of the gap.

## How it works

There are two offline steps and two online steps.

```mermaid
flowchart LR
    subgraph Offline["Offline, once"]
        A["Corpus<br/>all documents"] --> B["Probe bank<br/>K yes/no questions"]
        B --> C["LLM annotator<br/>prefix-cached"]
        C --> D["Probe matrix<br/>sparse p(yes)"]
    end
    subgraph Online["Online, per query"]
        E["Query<br/>oblique request"] --> F["Probe mapper<br/>one LLM call"]
        F --> G["Score<br/>sparse dot + dense"]
        G --> H["Top-k<br/>to reranker or user"]
    end
    B --> F
    D --> G
```

The probe bank feeds both paths: the annotator answers every probe offline, and the mapper chooses among the same probes per query.

1. **Build the probe bank (offline).** Sample 300–1,000 documents. Ask an LLM for yes/no questions an analyst might ask about documents like these, focused on latent properties: stance, tone, rhetorical device, reasoning move, assistant behavior. Embed the questions, cluster to remove near-duplicates, and keep K of them (start with 500; aim for 1,000–4,000). Never write probes from the benchmark's queries, or you are testing leakage.
2. **Annotate the corpus (offline).** For each document and probe, prompt the model with the document, then the probe, then "Answer Yes or No:". Read the probability of the "Yes" token from one forward pass, with no generation. Store p(yes) in a sparse document × probe matrix, keeping values above a threshold such as 0.5.
3. **Map the query to probes (online).** Embed the query and pull the 100 nearest probes by text similarity. One LLM call then picks 5–20 of them and gives each a weight. Negative weights let a query say what must be absent. For example, "implicit stance only" maps to a negative weight on "Does it state the stance outright?".
4. **Score (online).** Sum the weighted probe scores through an inverted index on probes, then fuse with a dense retriever's ranking.

The score for query q and document d:

$$
s(q,d) = \lambda \cdot \mathrm{dense}(q,d) + (1-\lambda) \sum_{j \in P(q)} w_{qj} \, p_{dj}
$$

Here P(q) is the set of probes the query selected, w is each probe's weight (which can be negative), and p is the stored p(yes). Reciprocal-rank fusion is a fine alternative to the λ mix and needs no tuning.

## Making it cheap

Naive annotation is N documents × K probes forward passes. The core systems trick is to make the document a shared prefix, so its KV cache is computed once and each probe adds only about 20 tokens.

- **Prefix caching.** Put the document before the probe in every prompt. Serve with vLLM (automatic prefix caching) or SGLang (RadixAttention), and submit all of a document's probes together so they hit the warm cache. Request `max_tokens=1` with logprobs.
- **Rough budget, Math task.** 3,508 documents × 500 probes is about 1.75M probe evaluations, or roughly 35M new prefill tokens. That is likely a few GPU-hours with a 4–8B model on one modern GPU. This is an estimate; measure your own throughput before scaling K.
- **Probe hierarchies for bigger corpora.** Twitter has 72k tweets, and 2,000 probes would mean about 144M evaluations. Group probes under coarse parents ("Is this sarcastic at all?") and ask the children only when the parent says yes.
- **Distill the annotator.** Label a few thousand documents with the LLM, then train small heads on a frozen embedder to predict each probe's p(yes). Annotating the rest of the corpus then costs one embedding per document. Report how much quality drops; that trade-off is a good systems result in itself.
- **Measure everything.** Log GPU-hours, tokens, cache hit rate, index size, and p50/p95 query latency. These numbers become your cost axis.

## First experiment

Start with Math Meta-Program: 3,508 problems and 151 queries, small enough to annotate fully. Move to Twitter-Conflict only once Math works end to end.

- [ ] Load the [OBLIQ-Bench data](https://huggingface.co/datasets/dianetc/OBLIQ-Bench) and run BM25 and Qwen3-Embedding-0.6B. Check that you land near the paper's gold NDCG@10 (about .022 and .116).
- [ ] Generate a 500-probe bank from 300 sampled problems, aimed at abstract proof moves, not topics. Read 50 probes by hand before going on.
- [ ] Annotate the corpus with a 4–8B model in vLLM using prefix caching and Yes-token logprobs. Spot-check 30 answers by hand.
- [ ] Write the query-to-probe mapping prompt, including negative weights, and score probes-only.
- [ ] Fuse with the dense ranking and evaluate.
- [ ] Ablate: K (100, 500, 2,000), soft p(yes) vs. a hard threshold, with vs. without negative weights.

A useful variant for Math: for documents only, have the probes read a short LLM-written solution sketch along with the problem. In the paper, giving the oracle solutions raised it from .329 to .473 pooled NDCG@10.

## Baselines and success criteria

A higher Recall@100 than dense retrieval already matters, because first-stage recall is the bottleneck the benchmark exposes. The headline result would be probe + dense fusion beating the paper's GPT-5.2 multi-hop agent at a fraction of its per-query cost.

| Reference point | Math gold NDCG@10 | Twitter gold NDCG@10 | Source |
| --- | --- | --- | --- |
| BM25 | .022 | .000 | Run yourself |
| Qwen3-Embedding-0.6B | .116 | .008 | Run yourself |
| Gemini-Embedding-2 | .144 | .068 | Paper |
| GPT-5.2 multi-hop agent | .161 | .141 | Paper (target) |
| Oracle GPT-5.2 tournament | .279 | .331 | Paper (ceiling) |

Report gold labels as your primary metric, since pooled labels depend on which systems were pooled. Alongside quality, report:

- NDCG@10 and Recall@100
- Offline GPU-hours and tokens to build the index
- Index size
- Per-query LLM tokens and p50/p95 latency

The main figure is quality against per-query cost, with the paper's systems plotted as reference points.

## Risks and extensions

The biggest risk is coverage: a query may need an attribute no probe asks about. Measure how often the mapper finds no good probe, and fall back to dense retrieval for those queries.

- **Leakage.** The benchmark's labels came from LLM annotation through a similar lens. Keep probe generation generic and blind to the queries, and state this caveat in the write-up.
- **Calibration.** Yes-token probabilities from small models can be skewed toward yes or no. Calibrate each probe against a few hand labels, or rank by within-probe percentile.
- **Cost at scale.** WildChat has over 500k long conversations. Treat it as out of scope unless distillation works.

Extensions if the core works:

- **Lazy probes.** When a query needs a missing probe, write it on the fly and answer it only for the top 500 dense candidates. The bank grows with use.
- **Learned probe selection.** Train the mapper on queries where the oracle labels are known.
- **Interpretability demo.** Show why a document matched, as the list of probes it satisfied. This makes a strong live demo.

## Sources

- [OBLIQ-Bench paper (Tchuindjo, Shah, Khattab)](https://arxiv.org/pdf/2605.06235)
- [OBLIQ-Bench dataset on Hugging Face](https://huggingface.co/datasets/dianetc/OBLIQ-Bench)

