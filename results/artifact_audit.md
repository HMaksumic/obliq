# Authorship or filler separation? Audit of the Writing-Style feedback loop

2026-11-22. Evaluation only: saved run-3 rankings, cached Sonnet verdicts, gold qrels and excluded ids; no API calls, no tuning. Replaying every arm from the cached verdicts reproduces the saved run on all 512 queries. CIs resample the 55 query authors. Code: `src/artifact_audit.py`; full output: `results/artifact_audit.txt`.

**Setting.** 513 of the 10,389 documents are a query snippet or gold for some query; the other 9,876 are filler. Filler is shorter and has near-duplicate clusters, so it can be told apart without any authorship signal (author-blind rule: AUC 0.906).

## Findings

**Separation alone produces nothing; separation plus a weak author ranking produces a lot.**
- Author-blind, query-independent rules (length, LUAR neighbour density, both) score 0.004-0.013 nDCG@10, and a random order of the 513 non-filler docs 0.020.
- LUAR restricted to the non-filler docs scores 0.294 [0.260, 0.328], against 0.207 on the full corpus (+0.087; R@100 0.376 to 0.669).

**On the size of the gain, perfect separation could account for the cascade-to-loop gain.** A cascade given perfect filler removal (Sonnet judges LUAR's top 50 non-filler docs) scores 0.532 to 0.575: the bounds count uncached verdicts (42%) as "no" or as perfect. That is +0.15 to +0.19 over the cascade's 0.382, the same size as the loop's gain over the cascade (+0.179 [+0.151, +0.207]). The loop's real-data gain over the cascade therefore cannot be credited to authorship on its size.

**But the loop does more than separate.**
- It never sees which docs are filler, still judges 20 filler docs per query, and yet scores 0.562 on the full corpus and 0.585 [0.529, 0.638] with filler removed. That is level with or above the oracle-separation cascade.
- Per non-filler judgment, its judged docs hold 4.72 gold among 29.6 non-filler (16%). The oracle-separation cascade finds 4.50 among 50 (9%). So the loop is better at finding the query's author within the non-filler pool, not just at avoiding filler.
- On the synthetic set, which has no filler artifact, the loop also beat the cascade: +0.068 live, +0.15 with a perfect verifier.

**Robust Rocchio's gain over the loop is not separation.** Robust - loop is +0.047 [+0.028, +0.068] on the full corpus and +0.050 [+0.032, +0.070] with filler removed. Robust scores 0.635 with filler removed, above the oracle-separation cascade's upper bound (0.575), while still judging 19 filler docs per query. The earlier worry that its CSLS term mostly rewards non-filler is not borne out at this level.

**Sonnet's verdicts are author-specific.** It says yes to 87% of gold, 6.0% [4.7%, 7.5%] of wrong-author non-filler and 3.0% [2.3%, 3.8%] of filler. It is twice as likely to wrongly accept a non-filler snippet as a filler one, but far below its rate on the right author.

| Mean docs per query | Top 10: gold / wrong-author non-filler / filler | Judged 50: gold / wrong-author non-filler / filler |
|---|---|---|
| LUAR | 1.43 / 3.43 / 5.15 | 2.59 / 14.25 / 33.16 (its top 50) |
| Cascade | 2.41 / 2.13 / 5.46 | 2.59 / 14.25 / 33.16 |
| Loop (run 2) | 4.13 / 3.47 / 2.40 | 4.72 / 24.91 / 20.38 |
| Robust (run 3) | 4.56 / 3.16 / 2.27 | 5.47 / 25.41 / 19.12 |

The loop's top 10 trades filler for gold, while wrong-author non-filler stays level with LUAR's. Its judged docs and top 100 move strongly into the non-filler region (top 100: 46 wrong-author non-filler against LUAR's 25).

## Prime vs OpenRouter

- **Requests are identical by construction:** same model id, max_tokens, effort, JSON schema and prompt. Prime's backend changes only the URL and key.
- **Tokenization matches:** both backends' prompt-token counts fit the rebuilt prompts with the same line (0.3135 vs 0.3127 tokens per character, intercept 329 vs 331), consistent with the same tokenizer and template. The response's model id was not recorded.
- **No anomalous cached records** in either cache (0 of 575 and 0 of 3,417). Failed attempts are not recoverable: only strictly parsed replies were kept, any other reply was retried, and no query failed. There was nothing to exclude.
- **Miss rate on gold:**
  - Cascade candidates: 6.2% [3.2%, 9.8%] via OpenRouter (first 144) and 12.4% [8.3%, 17.1%] via Prime (other 368).
  - Loop candidates: 10.1% and 13.4%.
  - Within the 51 authors judged in both parts, Prime - OpenRouter is +4.7% [-0.9%, +10.0%] on cascade candidates: probably somewhat higher, but not significant once author is controlled for.

## What to claim

- Robust Rocchio's 0.609 on all 512 queries stands as measured, and its gain over the frozen loop is authorship, not filler separation.
- The loop's large gain over the cascade on real data is partly separation. Perfect separation would give the cascade a gain of the same size, so the real-data cascade-to-loop gain overstates the authorship effect. The synthetic results (+0.068 live) are the cleaner estimate of it.
- Every absolute score on this benchmark, including published ones, benefits from the filler being separable. LUAR alone gains +0.087 from perfect filler removal.
