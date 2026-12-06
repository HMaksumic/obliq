"""Other same-author judges for the Writing-Style feedback loop, as drop-in replacements for Sonnet.

PrimeJudge(model, effort)
    A backend for verifier.Verifier: any model on Prime Intellect's inference gateway (PRIME_API_KEY), sent the
    frozen verifier prompt (verifier.PROMPT, up to 25 candidates per call) unchanged. Only the model and, for
    reasoning models, the effort change. If a model rejects strict JSON-schema output, the call is retried once
    without it; the verdicts are then parsed from the reply's JSON object. The cost of each call comes from the
    gateway's usage.cost, else from the model's list price on /models.

TinkerVerifier(path, sampler_path, threshold)
    Duck-types verifier.Verifier for qac_live.process: a Qwen judge fine-tuned on Tinker (judge_tinker.py) that
    reads one candidate at a time (judge_prompts.author) and says yes when p(yes) >= threshold. Every p(yes) is
    cached, so a final reranker (part D) can reuse them. Cost: Tinker bills tokens; we record prompt tokens.

Spec strings (judge_ladder.py --judge):
    prime:<model>[:<effort>]          e.g. prime:anthropic/claude-sonnet-5.5:medium, prime:google/gemma-4-31b-it
    tinker:<run name>@<threshold>     e.g. tinker:au8b_full_lr2e-4@0.8  (run under judge_author/runs/;
                                      "base" = untrained Qwen3-8B)
"""
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import verifier as V

ROOT = Path(__file__).resolve().parent.parent
PRIME_URL = "https://api.pinference.ai/api/v1"
_PRICES = {}


def prime_prices():
    """{model id: (USD per input token, USD per output token)} from the gateway's model list (cached)."""
    if not _PRICES:
        import requests
        r = requests.get(f"{PRIME_URL}/models", headers={"Authorization": f"Bearer {os.environ['PRIME_API_KEY']}"},
                         timeout=60)
        for m in r.json()["data"]:
            p = m.get("pricing") or {}
            if p.get("input_usd_per_mtok") is not None:
                _PRICES[m["id"]] = (p["input_usd_per_mtok"] / 1e6, (p.get("output_usd_per_mtok") or 0) / 1e6)
    return _PRICES


class PrimeJudge(V.OpenRouter):
    URL = f"{PRIME_URL}/chat/completions"

    def __init__(self, model, effort=None):
        import requests
        self.session, self.key = requests.Session(), os.environ["PRIME_API_KEY"]
        self.model, self.effort = model, effort
        self.name = f"prime:{model}" + (f":{effort}" if effort else "")
        self.schema_ok = True
        self.price = prime_prices().get(model)
        if self.price is None:
            raise SystemExit(f"{model} is not on the Prime gateway (see {PRIME_URL}/models)")

    def __call__(self, prompt):
        body = {"model": self.model, "max_tokens": V.MAX_TOKENS, "usage": {"include": True},
                "messages": [{"role": "user", "content": prompt}]}
        if self.effort:
            body["reasoning"] = {"effort": self.effort}
        if self.schema_ok:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "verdicts", "strict": True, "schema": V.SCHEMA}}
        r = self.session.post(self.URL, json=body, timeout=600, headers={"Authorization": f"Bearer {self.key}"})
        d = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        if r.status_code != 200 or "choices" not in d:
            if self.schema_ok and r.status_code in (400, 422) and "schema" in str(d).lower() + r.text.lower():
                self.schema_ok = False  # this model cannot do strict JSON schema: ask in the prompt instead
                return self(prompt + '\n\nAnswer with only a JSON object: {"items": [{"id": 1, "same_author": true}, ...]}')
            raise RuntimeError(f"HTTP {r.status_code}: {(str(d) or r.text)[:300]}")
        u, ch = d.get("usage") or {}, d["choices"][0]
        text = ch["message"]["content"] or ""
        m = re.search(r"\{.*\}", text, re.S)  # tolerate prose or code fences around the JSON
        text = m.group(0) if m else text
        pt, ct = u.get("prompt_tokens") or 0, u.get("completion_tokens") or 0
        cost = float(u.get("cost") or 0.0) or pt * self.price[0] + ct * self.price[1]
        return V.Reply(text, ch.get("finish_reason") in ("stop", "end_turn"), cost, pt, ct,
                       (u.get("completion_tokens_details") or {}).get("reasoning_tokens"), d.get("provider"))


class TinkerVerifier:
    """Same interface as verifier.Verifier (judge, cost, cost_before, wasted, qc, path) for qac_live.process."""

    def __init__(self, path, run, threshold, workers=32):
        import tinker
        from transformers import AutoTokenizer
        from judge_prompts import author
        self.path, self.threshold, self.render = Path(path), threshold, author
        self.lock, self.p, self.qc = threading.Lock(), {}, {}
        self.cost = self.cost_before = self.wasted = 0.0
        self.tokens, self.calls = 0, 0
        if self.path.exists():
            for r in map(json.loads, open(self.path)):
                self.p[(r["qid"], r["doc"])] = r["p_yes"]
        self.run = run
        self.client = self._connect()
        self.tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
        self.yes = [self.tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "yes")]
        self.no = [self.tok.encode(w, add_special_tokens=False)[0] for w in ("No", "no")]
        self.params = tinker.SamplingParams(max_tokens=1, temperature=1.0)
        self.pool = ThreadPoolExecutor(workers)
        self.name = f"tinker:{run}@{threshold}"

    def _connect(self):
        import tinker
        if self.run == "base":  # the untrained model, same prompt
            c = tinker.ServiceClient().create_sampling_client(base_model="Qwen/Qwen3-8B")
        else:
            sp = (ROOT / "judge_author" / "runs" / self.run / "sampler_path.txt").read_text().strip()
            c = tinker.ServiceClient().create_sampling_client(model_path=sp)
        return c.result() if hasattr(c, "result") else c

    def _p(self, query, doc_text):
        import math
        import numpy as np
        import tinker
        system, user = self.render(query, doc_text)
        s = self.tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = self.tok.encode(s, add_special_tokens=False)
        for attempt in range(4):  # an expired Tinker session (no heartbeat) is reopened; the judge is unchanged
            try:
                client = self.client
                out = client.sample(prompt=tinker.ModelInput.from_ints(ids), num_samples=1,
                                    sampling_params=self.params, topk_sample_logprobs=20).result(timeout=180)
                break
            except Exception as e:  # expired session, or a request that hangs: reconnect and retry
                hung = "timeout" in type(e).__name__.lower() or "timed out" in str(e).lower()
                if attempt == 3 or not (hung or "expired" in str(e).lower()):
                    raise
                with self.lock:
                    if self.client is client:
                        self.client = self._connect()
        lp = dict(out.sequences[0].topk_logprobs[0])
        lse = lambda t: np.logaddexp.reduce([lp.get(i, -1e4) for i in t])  # noqa: E731
        x = float(np.clip(lse(self.yes) - lse(self.no), -50, 50))
        return 1 / (1 + math.exp(-x)), len(ids)

    def judge(self, qid, query, docs, text):
        with self.lock:
            new = [d for d in docs if (qid, d) not in self.p]
        if new:
            res = list(self.pool.map(lambda d: self._p(query, text[d]), new))
            with self.lock:
                with open(self.path, "a") as f:
                    for d, (p, n) in zip(new, res):
                        self.p[(qid, d)] = p
                        self.tokens += n
                        self.calls += 1
                        f.write(json.dumps({"qid": qid, "doc": d, "p_yes": p, "tokens": n}) + "\n")
        with self.lock:
            return [int(self.p[(qid, d)] >= self.threshold) for d in docs]


def make(spec, path, max_usd):
    """A verifier for qac_live.process from a spec string (see the module docstring)."""
    kind, rest = spec.split(":", 1)
    if kind == "prime":
        model, _, effort = rest.partition(":")  # gateway model ids contain "/" but never ":"
        return V.Verifier(path, max_usd, PrimeJudge(model, effort or None))
    if kind == "tinker":
        run, _, t = rest.partition("@")
        return TinkerVerifier(path, run, float(t or 0.5))
    raise SystemExit(f"unknown judge spec {spec}")
