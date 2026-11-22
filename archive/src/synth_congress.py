"""Synthetic Congress tip-of-the-tongue queries for tuning; the real 254 queries stay untouched.

Seeds are random corpus passages. Sonnet gets the benchmark's own generation prompt (OBLIQ-Bench
App. D.5.1, verbatim) and rates memorability; seeds rated >= 3 become queries whose single gold is the
seed. The paper's second pass (opening-style diversification, App. D.5.2) is folded into the same call
by assigning one of its 15 opening styles at random.

    python synth_congress.py --n 450                     # -> data/congress_synth/
    python synth_congress.py --n 450 --seed 4 --append   # more queries from new seeds
"""
import argparse
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC, OUT = ROOT / "data" / "congress", ROOT / "data" / "congress_synth"

SYSTEM = """You are helping construct a "Tip of the Tongue" (ToT) information retrieval benchmark over US congressional hearing transcripts.
You will be shown a passage from a hearing—typically a Q&A exchange between a legislator and a tech industry witness.
Your job:
1. RATE the passage's memorability (1-5):
• 1 = boring procedural, nobody would remember
• 2 = mildly interesting but generic
• 3 = somewhat memorable, has a specific detail worth recalling
• 4 = very memorable, a distinct confrontation or revelation
• 5 = iconic, widely reported moment
2. If memorability ≥ 3, write a ToT POST (∼200 words, written as someone posting on Reddit trying to recall this moment):
MUST FOLLOW:
• Do NOT include names of any person, company, platform, committee, or legislation
• Do NOT include dates, years, or exact identifiers
• Reflect imperfect memory: mix up minor details, be uncertain about specifics, conflate with adjacent moments. Do NOT explicitly say "I'm not sure"—state distorted details naturally
• Describe what happened in indirect, experiential terms—what it felt like, the dynamic, body language, tone
• Natural conversational tone. No formal writing. Write like you're posting on Reddit
• Skip greetings like "Hey everyone"—begin directly with your memory
• End with an open-ended question inviting others to help find it
• The post must be genuinely hard for search to match. Avoid verbatim words from the passage
COULD FOLLOW:
• Set the scene with a personal anecdote about when/where you encountered this
• Focus on emotional impact—tension, awkward silence, audible reaction
• Make subtle comparisons to similar moments without naming them
• Include 1-2 plausible but INCORRECT details (memory distortion)
• Mention sensory details: camera zoom, sounds from gallery, fidgeting
• Reference the emotional arc: buildup, confrontation, deflection
BAD (keywords overlap, too specific):
"When did the Facebook CEO testify about data privacy before the Senate?"
GOOD (∼200 words, oblique, personal, distorted):
"So I was procrastinating at work a few years back and ended up watching one of those government hearings where they bring in tech people, and there was this one exchange that's stuck with me. One of the older guys on the panel—I want to say he was from somewhere in the south but I might be mixing him up—he pulled out what looked like a printout of something from inside the company itself. Like internal stuff. And he read part of it out loud, and the exec at the table just had this deer-in-headlights moment..."

Open the post in this style: {style}"""

STYLES = ["Frustrated question (\"This has been driving me crazy...\")", "Mid-thought, no preamble (\"Ok so there was this hearing where...\")",
          "Setting a scene (\"I was at my desk / on the couch...\")", "A comparison (\"It was kind of like that other time when...\")",
          "Challenge to the reader (\"Does anyone else remember...\")", "Stating what stuck (\"The thing that always stuck with me was...\")",
          "Diving straight in (\"There's this clip where...\")", "Temporal anchoring (\"A couple years back, maybe around election season...\")",
          "Explaining why you're posting (\"My coworker mentioned something today...\")", "Emotional reaction first (\"I still get secondhand embarrassment...\")",
          "A disclaimer (\"I might be mixing up two different things here but...\")", "Referring to how you saw it (\"Someone sent me a clip once of...\")",
          "Strong opinion opener (\"Honestly one of the wildest moments...\")", "A question to yourself (\"Why can I never find this clip again?\")",
          "Anchoring to another memory (\"So right around the time that scandal...\")"]

SCHEMA = {"type": "object", "properties": {"memorability": {"type": "integer"}, "post": {"type": "string"}},
          "required": ["memorability", "post"], "additionalProperties": False}


def main(args):
    import anthropic
    C = [json.loads(l) for l in open(SRC / "corpus.jsonl")]
    rng = random.Random(args.seed)
    seeds = rng.sample(C, args.n)
    styles = [rng.choice(STYLES) for _ in seeds]
    client, lock, tot = anthropic.Anthropic(max_retries=8), threading.Lock(), [0, 0]

    def one(i):
        m = client.messages.create(
            model="claude-sonnet-5-5", max_tokens=8000, system=SYSTEM.format(style=styles[i]),
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": "PASSAGE: " + seeds[i]["text"]}])
        with lock:
            tot[0] += m.usage.input_tokens
            tot[1] += m.usage.output_tokens
        return i, m

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, range(len(seeds))))
    OUT.mkdir(exist_ok=True)
    if not (OUT / "corpus.jsonl").exists():
        (OUT / "corpus.jsonl").symlink_to(SRC / "corpus.jsonl")
    mode = "a" if args.append else "w"
    kept = sum(1 for _ in open(OUT / "queries.jsonl")) if args.append else 0
    used = {json.loads(l)["seed"] for l in open(OUT / "meta.jsonl")} if args.append else set()
    ratings = []
    with open(OUT / "queries.jsonl", mode) as fq, open(OUT / "qrels.tsv", mode) as fr, open(OUT / "meta.jsonl", mode) as fm:
        if not args.append:
            fr.write("query-id\tcorpus-id\tscore\n")
        for i, m in res:
            if m.stop_reason != "end_turn" or seeds[i]["_id"] in used:
                continue
            r = json.loads(next(b.text for b in m.content if b.type == "text"))
            ratings.append(r["memorability"])
            fm.write(json.dumps({"seed": seeds[i]["_id"], "style": styles[i], **r}) + "\n")
            if r["memorability"] >= 3 and r["post"].strip():
                qid = f"c{kept:04d}"
                fq.write(json.dumps({"_id": qid, "text": r["post"].strip()}) + "\n")
                fr.write(f"{qid}\t{seeds[i]['_id']}\t1\n")
                kept += 1
    from collections import Counter
    print(f"memorability {dict(sorted(Counter(ratings).items()))}; total kept {kept}; "
          f"{tot[0]:,} in / {tot[1]:,} out (~${tot[0] * 2e-6 + tot[1] * 10e-6:.2f})")


HARDEN = """Below is a forum post in which someone tries to recall a moment from a US congressional hearing. It will be used as a search query in a benchmark where queries must be genuinely hard for search, so harden it:

- Shorten it to about 110 words.
- Remove subject-matter specifics that would let keyword or topic search find the passage: the policy area, programs, agencies, products, technologies, places, numbers and distinctive terms. Refer to the subject only vaguely if at all ("some program", "the thing they were funding").
- Keep what a viewer would remember about the exchange itself: who was pressing whom (by role), the dynamic, the emotional register, the rhetorical moves (a trap, a deflection, a reluctant admission, stonewalling), body language and tone.
- Keep the casual Reddit voice, the opening style, any memory distortions (wrong details stay wrong), and the closing question.

Output only the rewritten post.

POST
{post}"""


def harden(args):
    """Second-stage hardening (the benchmark's "hardening pass"): data/congress_synth -> data/congress_synth2."""
    import anthropic
    src, dst = OUT, ROOT / "data" / "congress_synth2"
    Q = [json.loads(l) for l in open(src / "queries.jsonl")]
    client, lock, tot = anthropic.Anthropic(max_retries=8), threading.Lock(), [0, 0]

    def one(q):
        m = client.messages.create(model="claude-sonnet-5-5", max_tokens=4000, output_config={"effort": "low"},
                                   messages=[{"role": "user", "content": HARDEN.format(post=q["text"])}])
        with lock:
            tot[0] += m.usage.input_tokens
            tot[1] += m.usage.output_tokens
        t = next((b.text for b in m.content if b.type == "text"), "").strip()
        if not t:
            print(q["_id"], "no rewrite (", m.stop_reason, "); keeping the original post", flush=True)
        return {"_id": q["_id"], "text": t or q["text"]}

    with ThreadPoolExecutor(8) as ex:
        H = list(ex.map(one, Q))
    dst.mkdir(exist_ok=True)
    for f in ("corpus.jsonl",):
        if not (dst / f).exists():
            (dst / f).symlink_to(SRC / f)
    (dst / "qrels.tsv").write_text((src / "qrels.tsv").read_text())
    with open(dst / "queries.jsonl", "w") as f:
        f.writelines(json.dumps(h) + "\n" for h in H)
    print(f"hardened {len(H)} queries; ~${tot[0] * 2e-6 + tot[1] * 10e-6:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=450)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--append", action="store_true", help="add queries from new seeds to the existing set")
    ap.add_argument("--harden", action="store_true", help="write the hardened set data/congress_synth2")
    a = ap.parse_args()
    harden(a) if a.harden else main(a)
