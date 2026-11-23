"""The live yes/no verifier: Sonnet 5.5 judges "same author as the query?" for up to 25 candidates per call.

Shared by every live step of the feedback loop (qac_live.py). Verdicts are cached per (query, doc) in a JSONL
file, one line per call, so a rerun or a resumed run never pays twice, and every arm that asks about the same
document within a query gets the same verdict.

Three backends send the same prompt, model and effort:
  openrouter  OpenRouter chat completions (OPENROUTER_API_KEY). Runs 1 and 2 (to 144 real queries) used this one.
  prime       Prime Intellect's inference gateway (PRIME_API_KEY), same model id as OpenRouter.
  anthropic   The Anthropic Messages API (ANTHROPIC_API_KEY or an `ant auth login` profile).
Each cached call records its backend. Switching backends mid-run keeps the model, prompt and effort, but record
the switch in the frozen-config file before running. No refusal fallback is configured on purpose: a fallback
to another model would silently change the verifier; a refused call fails and is retried like any other.
"""
import json
import os
import random
import threading
import time
from dataclasses import dataclass

MODEL = "anthropic/claude-sonnet-5.5"  # the verifier's identity in frozen configs (OpenRouter's name for it)
EFFORT = "medium"  # as in writing_big.py's listwise rerank
MAX_TOKENS = 16000
TEXT_CHARS = 3000  # each passage is whitespace-normalized and cut to this many characters

# USD per token (input, output), first-party API list prices; OpenRouter reports its own cost per call.
PRICE = {"claude-sonnet-5-5": (2e-6, 10e-6), "claude-haiku-4-5": (1e-6, 5e-6), "claude-opus-5-5": (4e-6, 20e-6)}

# The first two paragraphs are writing_big.ALIGNED verbatim; only the task changes (yes/no instead of a ranking).
PROMPT = """You are an expert in authorship analysis and stylometry. Below are a QUERY passage and {k} CANDIDATE passages. For each candidate, decide whether it was written by the same author as the query.

Judge writing style, not topic: sentence rhythm and syntactic patterns, hedging and epistemic stance, characteristic vocabulary and phrasing, punctuation and formatting habits, tone and rhetorical posture. The same author writes about many different topics, so a candidate on the same topic as the query is NOT more likely to be by the same author for that reason.

Any number of the candidates, including none or all, may be by the query's author.

QUERY
{query}

CANDIDATES
{cands}

Return a verdict for every candidate, by number."""

SCHEMA = {"type": "object", "properties": {"items": {"type": "array", "items": {
    "type": "object", "properties": {"id": {"type": "integer"}, "same_author": {"type": "boolean"}},
    "required": ["id", "same_author"], "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False}


def norm(t):
    return " ".join(t.split())[:TEXT_CHARS]


class BudgetExceeded(Exception):
    pass


@dataclass
class Reply:
    text: str  # the JSON verdict object as returned
    complete: bool  # False if the model stopped for any reason other than finishing (truncation, refusal)
    cost: float  # USD
    prompt_tokens: int = None
    completion_tokens: int = None
    reasoning_tokens: int = None
    provider: str = None


class OpenRouter:
    name, model = "openrouter", MODEL
    URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self):
        import requests
        self.session, self.key = requests.Session(), os.environ["OPENROUTER_API_KEY"]

    def __call__(self, prompt):
        body = {"model": self.model, "max_tokens": MAX_TOKENS, "reasoning": {"effort": EFFORT}, "usage": {"include": True},
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "verdicts", "strict": True, "schema": SCHEMA}},
                "messages": [{"role": "user", "content": prompt}]}
        r = self.session.post(self.URL, json=body, timeout=600, headers={"Authorization": f"Bearer {self.key}"})
        d = r.json()
        if r.status_code != 200 or "choices" not in d:
            raise RuntimeError(f"HTTP {r.status_code}: {str(d)[:300]}")
        u, ch = d.get("usage") or {}, d["choices"][0]
        return Reply(ch["message"]["content"], ch.get("finish_reason") == "stop", float(u.get("cost") or 0.0),
                     u.get("prompt_tokens"), u.get("completion_tokens"),
                     (u.get("completion_tokens_details") or {}).get("reasoning_tokens"), d.get("provider"))


class Prime(OpenRouter):
    """Prime Intellect's inference gateway (PRIME_API_KEY): OpenAI-compatible and serving the same model id as
    OpenRouter. Its default reasoning effort for this model is "high", so the frozen "medium" is always sent.
    The cost comes from the response's usage.cost when present, else from the token counts at list price."""
    name, model = "prime", MODEL
    URL = "https://api.pinference.ai/api/v1/chat/completions"

    def __init__(self):
        import requests
        self.session, self.key = requests.Session(), os.environ["PRIME_API_KEY"]

    def __call__(self, prompt):
        rep = super().__call__(prompt)
        if not rep.cost and rep.prompt_tokens is not None:
            pi, po = PRICE["claude-sonnet-5-5"]
            rep.cost = rep.prompt_tokens * pi + (rep.completion_tokens or 0) * po
        return rep


class Anthropic:
    name, model = "anthropic", "claude-sonnet-5-5"

    def __init__(self):
        import anthropic
        self.client = anthropic.Anthropic()

    def __call__(self, prompt):
        m = self.client.messages.create(
            model=self.model, max_tokens=MAX_TOKENS,
            output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": prompt}])
        pi, po = PRICE[self.model]
        text = next((b.text for b in m.content if b.type == "text"), "")
        return Reply(text, m.stop_reason == "end_turn", m.usage.input_tokens * pi + m.usage.output_tokens * po,
                     m.usage.input_tokens, m.usage.output_tokens, None, "anthropic")


BACKENDS = {"openrouter": OpenRouter, "prime": Prime, "anthropic": Anthropic}


class Verifier:
    """Cached, budget-capped yes/no verdicts. Thread-safe: queries run in parallel and share one instance.

    path        JSONL cache; existing lines are loaded, and their cost counts toward max_usd
    max_usd     hard cap on the cost recorded in this cache; no call starts once it is reached
    backend     a name in BACKENDS, or any callable prompt -> Reply (the tests pass a fake)
    seed_paths  other caches whose verdicts are reused read-only; their cost does not count toward max_usd
    """

    ATTEMPTS = 6

    def __init__(self, path, max_usd, backend="openrouter", seed_paths=()):
        self.path, self.max_usd, self.lock = path, max_usd, threading.Lock()
        self.v, self.cost, self.calls, self.wasted, self.qc = {}, 0.0, 0, 0.0, {}
        self.seeded = 0
        for sp in seed_paths:
            with open(sp) as f:
                for r in map(json.loads, f):
                    self.v.update({(r["qid"], d): y for d, y in zip(r["docs"], r["verdicts"])})
                    self.seeded += len(r["docs"])
        if path.exists():
            with open(path) as f:
                recs = [json.loads(l) for l in f]
            for r in recs:
                self.v.update({(r["qid"], d): y for d, y in zip(r["docs"], r["verdicts"])})
                self.cost += r["cost"]
                self.calls += 1
                self.qc[r["qid"]] = self.qc.get(r["qid"], 0.0) + r["cost"]
        self.cost_before = self.cost
        self._backend, self._client = backend, None

    @property
    def backend(self):
        """Created on first use, so cache-only work (scoring, resuming a finished run) needs no API key."""
        with self.lock:
            if self._client is None:
                self._client = BACKENDS[self._backend]() if isinstance(self._backend, str) else self._backend
            return self._client

    def judge(self, qid, query, docs, text):
        """Verdicts (1 = same author) for docs, in order; calls the model only for docs not yet judged."""
        with self.lock:
            new = [d for d in docs if (qid, d) not in self.v]
        if new:
            self.call(qid, query, new, text)
        with self.lock:
            return [self.v[(qid, d)] for d in docs]

    def call(self, qid, query, new, text):
        c = sorted(new)
        random.Random(qid + "|" + ",".join(c)).shuffle(c)  # candidate order carries no first-stage rank
        prompt = PROMPT.format(k=len(c), query=query, cands="\n\n".join(f"[{j + 1}] {text[d]}" for j, d in enumerate(c)))
        backend, err = self.backend, None
        for attempt in range(self.ATTEMPTS):
            with self.lock:
                if self.cost >= self.max_usd:
                    raise BudgetExceeded(f"spent ${self.cost:.2f} >= cap ${self.max_usd:.2f}")
            try:
                rep = backend(prompt)
                with self.lock:
                    self.cost += rep.cost
                ys = self.parse(rep, len(c))
                rec = {"qid": qid, "docs": c, "verdicts": [ys[j + 1] for j in range(len(c))], "cost": rep.cost,
                       "prompt_tokens": rep.prompt_tokens, "completion_tokens": rep.completion_tokens,
                       "reasoning_tokens": rep.reasoning_tokens, "provider": rep.provider,
                       "backend": getattr(backend, "name", "custom")}
                with self.lock:
                    self.v.update({(qid, dd): y for dd, y in zip(c, rec["verdicts"])})
                    self.calls += 1
                    self.qc[qid] = self.qc.get(qid, 0.0) + rep.cost
                    with open(self.path, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                return
            except BudgetExceeded:
                raise
            except Exception as e:  # network, HTTP, truncation, refusal, malformed JSON: retry with backoff
                err = e
                time.sleep(self.backoff(attempt))
        raise RuntimeError(f"{qid}: verifier failed {self.ATTEMPTS} times; last error: {err}")

    def parse(self, rep, k):
        """{candidate number: 0/1}; a reply that is incomplete or does not cover exactly 1..k is wasted."""
        try:
            if not rep.complete:
                raise RuntimeError("model stopped before finishing")
            items = json.loads(rep.text)["items"]
            got = sorted(x["id"] for x in items)
            if got != list(range(1, k + 1)):
                raise RuntimeError(f"ids {got} for {k} candidates")
            return {x["id"]: int(bool(x["same_author"])) for x in items}
        except Exception:
            with self.lock:
                self.wasted += rep.cost
            raise

    @staticmethod
    def backoff(attempt):
        return min(60, 5 * 2 ** attempt)
