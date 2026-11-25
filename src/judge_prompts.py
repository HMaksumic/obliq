"""Prompts for the pointwise yes/no judges, one per task: (system, user) for a (query, document) pair.

twitter  The "implicit" Twitter judge prompt of archive/src/qwen_rerank.py (render_parts(q, "implicit")),
         copied verbatim so the judge no longer imports the archived module.
author   The first two paragraphs of verifier.PROMPT (Sonnet's "same author?" verifier in the feedback loop)
         verbatim, with one candidate instead of up to 25 and a Yes/No answer instead of a JSON verdict list.
         Qwen and Sonnet are therefore told the same relevance criterion.
"""

TW_SYSTEM = ("You judge a search over tweets about the 2025-26 military conflict involving Iran, Israel and the "
             "United States. The search request describes a stance the wanted tweets take, often implicitly "
             "(sarcasm, irony, insinuation), and paraphrases names and places: for example \"the Levantine ally\" "
             "is Israel, \"the American head of state\" is the US president, \"the Persian Gulf nation\" is Iran.")
TW_IMPLICIT = (" The wanted tweets express the stance implicitly; tweets that state it outright, and news reports "
               "on the topic, are not wanted even when they agree with it.")
TW_QUESTION = ("\n\nDoes this tweet take the stance described in the search request implicitly (through sarcasm, "
               "irony, insinuation, framing or a rhetorical question)? Answer No if it states the stance outright "
               "or is a news report. Answer Yes or No.")

AUTHOR_SYSTEM = ("You are an expert in authorship analysis and stylometry. Below are a QUERY passage and a CANDIDATE "
                 "passage. Decide whether the candidate was written by the same author as the query.\n\n"
                 "Judge writing style, not topic: sentence rhythm and syntactic patterns, hedging and epistemic "
                 "stance, characteristic vocabulary and phrasing, punctuation and formatting habits, tone and "
                 "rhetorical posture. The same author writes about many different topics, so a candidate on the "
                 "same topic as the query is NOT more likely to be by the same author for that reason.")
AUTHOR_CHARS = 3000  # verifier.TEXT_CHARS: each passage is whitespace-normalized and cut to this length


def norm(t, n):
    return " ".join(t.split())[:n]


def twitter(query, doc):
    return TW_SYSTEM + TW_IMPLICIT, f"SEARCH REQUEST\n{query}\n\nTWEET\n{doc}{TW_QUESTION}"


def author(query, doc):
    user = (f"QUERY\n{norm(query, AUTHOR_CHARS)}\n\nCANDIDATE\n{norm(doc, AUTHOR_CHARS)}\n\n"
            "Was the candidate written by the same author as the query? Answer Yes or No.")
    return AUTHOR_SYSTEM, user


PROMPTS = {"twitter": twitter, "author": author}
