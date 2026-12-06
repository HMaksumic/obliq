"""Synthetic Writing-Style tuning set from an external authorship corpus (Blog Authorship Corpus,
tasksource/blog_authorship_corpus), shaped like the real task: ~1,000 authors x 10 snippets of
1,500-3,700 characters; a query is one snippet (excluded from its own results) and its gold is the
author's other 9. The real Writing-Style queries are never touched.

    python synth_writing.py            # -> data/writing_synth/
    python synth_writing.py --v2       # -> data/writing_synth2/: topic-diverse posts per author, names scrubbed

v2 mirrors the real construction (authors who write across unrelated subjects, names scrubbed): per
author, the 10 posts chosen by greedy farthest-point selection on TF-IDF cosine, so same-author gold
shares little topic; capitalized mid-sentence tokens that recur across an author's posts (names,
places, pets) are replaced by a placeholder.
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V2 = "--v2" in sys.argv
OUT = ROOT / "data" / ("writing_synth2" if V2 else "writing_synth")
N_AUTHORS, PER_AUTHOR, N_QUERIES = 1000, 10, 200
LO, HI = 1500, 3700


def diverse(posts, rng):
    """Greedy farthest-point selection on TF-IDF cosine, then scrub recurring proper nouns."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    X = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform(posts)
    S = (X @ X.T).toarray()
    chosen = [rng.randrange(len(posts))]
    while len(chosen) < PER_AUTHOR:
        chosen.append(min((i for i in range(len(posts)) if i not in chosen), key=lambda i: S[i, chosen].max()))
    picked = [posts[i] for i in chosen]
    caps = Counter(w for t in picked for w in set(re.findall(r"(?<=[a-z,;] )[A-Z][a-z]+", t)))
    names = {w for w, c in caps.items() if c >= 2}
    return [re.sub(r"\b(" + "|".join(map(re.escape, names)) + r")\b", "[NAME]", t) if names else t for t in picked]


def main():
    import pandas as pd
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("tasksource/blog_authorship_corpus", "blogtext.csv", repo_type="dataset")
    df = pd.read_csv(p, usecols=["id", "text"])
    df["text"] = df["text"].astype(str).map(lambda t: re.sub(r"\s+", " ", t).strip())
    df = df[df["text"].str.len().between(LO, HI)]
    df = df[df["text"].map(lambda t: sum(c.isascii() for c in t) / len(t) > 0.97)]  # English-ish
    df = df.drop_duplicates("text")
    groups = {a: g["text"].tolist() for a, g in df.groupby("id") if len(g) >= PER_AUTHOR}
    rng = random.Random(0)
    authors = rng.sample(sorted(groups), N_AUTHORS)
    OUT.mkdir(exist_ok=True)
    corpus, by_author = [], {}
    if V2:
        groups = {a: g for a, g in groups.items() if len(g) >= 2 * PER_AUTHOR}
        authors = rng.sample(sorted(groups), N_AUTHORS)
    for a in authors:
        posts = diverse(groups[a], rng) if V2 else rng.sample(groups[a], PER_AUTHOR)
        for t in posts:
            did = str(len(corpus) + 1)
            corpus.append({"_id": did, "text": t})
            by_author.setdefault(a, []).append(did)
    rng.shuffle(corpus)  # ids carry no author order once shuffled
    with open(OUT / "corpus.jsonl", "w") as f:
        f.writelines(json.dumps(d) + "\n" for d in corpus)
    text = {d["_id"]: d["text"] for d in corpus}
    qa = rng.sample(authors, N_QUERIES)
    with open(OUT / "queries.jsonl", "w") as fq, open(OUT / "qrels.tsv", "w") as fr:
        fr.write("query-id\tcorpus-id\tscore\n")
        ex = {}
        for i, a in enumerate(qa):
            q, *gold = by_author[a]
            qid = f"w{i:04d}"
            fq.write(json.dumps({"_id": qid, "text": text[q]}) + "\n")
            fr.writelines(f"{qid}\t{g}\t1\n" for g in gold)
            ex[qid] = [q]
    json.dump(ex, open(OUT / "per_query_excluded_ids.json", "w"))
    print(f"{len(groups)} eligible authors; corpus {len(corpus)} snippets from {N_AUTHORS} authors; {N_QUERIES} queries")


if __name__ == "__main__":
    main()
