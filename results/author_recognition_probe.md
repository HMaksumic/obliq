# Author recognition probe: does Sonnet know who wrote the real Writing-Style snippets?

2026-11-23. Limited probe of LLM contamination, run with the last of the OpenRouter credit ($0.096, 26 calls). Code: `src/author_recognition_probe.py`. Raw replies, which contain author names, are in `runs/writing/author_recognition_probe.jsonl` (gitignored). This file reports only aggregates.

**Why.** Robust Rocchio's 0.609 depends on Sonnet's same-author verdicts. The real snippets come from public articles by known researchers and bloggers, so Sonnet may have read them in training. If it recognises authors, from memory or from content clues, its verdicts are not pure stylometry.

**Design.** The authors are anonymous here, so a named author can't be checked against the truth. The probe tests consistency instead:
- **Authors:** 10 of the 55. Two are LUAR's first-stage outliers, forced in; the other 8 are random (seed 0).
- **Snippets:** two per author, each in a separate call.
- **Prompt:** Sonnet is told names and bylines were removed and asked to name the author or answer "unknown".
- **Recognised** means both calls give the same name, and that name is not given for any other author.
- **Controls:** 6 filler snippets (LWN.net, LessWrong, Quanta) give the base rate of named answers.
- **Model:** same as the verifier (OpenRouter `anthropic/claude-sonnet-5.5`), at low reasoning effort rather than the verifier's medium, to fit the budget. A frozen-effort run would probably recognise at least as often.

## Results

- **Sonnet recognises most of the authors:** 7 of 10 named consistently, 2 named once or inconsistently, and 1 unknown both times. No name was given for two different authors, so this is not one stock guess repeated.
- It named someone in 17 of 20 core snippets (mean confidence 67) and 3 of 6 filler snippets (59). The filler comes from public sites too, so filler names are not necessarily hallucinated.
- **Both LUAR outlier authors were recognised.**
- **What Sonnet based its answers on:** recall of specific posts (it named the post), blog names, and personal or project details left in the text (employer, family, tools the author wrote). Style alone was the stated basis only in the low-confidence answers.

Run-3 results for the probed authors:

| Group | Authors | Queries | LUAR | Cascade | Robust | Verifier yes on gold | Verifier yes on non-gold |
|---|---|---|---|---|---|---|---|
| Recognised | 7 | 55 | 0.336 | 0.503 | 0.742 | 0.901 | 0.047 |
| Not recognised | 3 | 26 | 0.145 | 0.299 | 0.460 | 0.845 | 0.098 |

The verifier rates are over robust Rocchio's judged documents.

## Reading

- **Sonnet's verdicts are at least partly identity recognition, not style matching.** On recognised authors it confirms more gold and accepts half as many wrong authors.
- **This does not show how much of 0.609 is inflated.** Recognised authors are also LUAR's easy authors (0.336 vs 0.145), so distinctiveness and fame are confounded. With 7 vs 3 authors there is no statistical power.
- **It affects the oracle comparison in both directions.** GPT-5.2 also reads public web text, so the paper's 0.515 tournament is plausibly helped the same way. Robust Rocchio vs the tournament is LLM-with-knowledge vs LLM-with-knowledge. The gaps over non-LLM systems (LUAR 0.207, OBLIQ-IR 0.211) and the "stylometric verifier" framing are what this undermines.
- **The LUAR-side check found no Reddit contamination.** MUD is Reddit comments from 2015-16. At least 141 of the 513 core snippets post-date it. Dropping LUAR's best 10 authors leaves robust Rocchio at 0.589.

## To settle it (needs credit)

- **All 55 authors**, 2 snippets each: about 110 calls, roughly $0.45 at low effort.
- **Then a per-author regression** of robust-minus-cascade gain and verifier accuracy on recognition, controlling for LUAR first-stage nDCG.
- **Causal check:** re-judge a fixed set of candidates with identifying details (named tools, employers, post titles, blog names) masked, and compare verdict accuracy on recognised authors.
