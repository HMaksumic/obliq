"""Unit and regression tests for the Writing-Style pipeline. No API calls, no model downloads.

    python src/pipeline.py test          # or: python -m unittest discover -s tests

Unit tests run anywhere. Regression tests check the committed results against local artifacts and are skipped
when those are missing (data/ from get_data.sh and synth_writing.py --v2; runs/ from the runs themselves):
  - LUAR's first stage on the real queries scores 0.207 nDCG@10 / 0.376 R@100;
  - replaying the frozen feedback loop from the cached Sonnet verdicts reproduces every saved ranking, on the
    synthetic eval split (0.410 vs 0.479) and on the 144 real queries run so far (0.408 vs 0.607);
  - the simulation reproduces its saved eval-split results.
Scoring saved rankings against gold is what the run reports already do; nothing here chooses a configuration.
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ["OBLIQ_TASK"] = "writing_synth2"  # the simulated verifier refuses any non-synthetic task

import common  # noqa: E402
import qac_live as L  # noqa: E402
import qac_sim as S  # noqa: E402
import score  # noqa: E402
import verifier as V  # noqa: E402

REAL, SYNTH = common.REAL, common.SYNTH


def have(*paths):
    return all((ROOT / p).exists() for p in paths)


class Metrics(unittest.TestCase):
    def test_ndcg(self):
        rel = {"a": 1, "b": 1}
        self.assertAlmostEqual(common.ndcg(["a", "b", "x"], rel), 1.0)
        self.assertAlmostEqual(common.ndcg(["x", "a"], rel), (1 / np.log2(3)) / (1 + 1 / np.log2(3)))
        self.assertEqual(common.ndcg(["x"], rel), 0.0)
        self.assertEqual(common.ndcg(["a"], {}), 0.0)

    def test_recall(self):
        self.assertEqual(common.recall(["a", "x"], {"a": 1, "b": 1, "c": 0}), 0.5)
        self.assertEqual(common.recall(["a"], {"a": 1}, k=0), 0.0)

    def test_rank_excludes(self):
        self.assertEqual(common.rank(np.array([0.1, 0.9, 0.5]), ["a", "b", "c"], ["b"], k=2), ["c", "a"])

    def test_rrf_and_run_of(self):
        A, B = np.array([[3.0, 2.0, 1.0]]), np.array([[1.0, 3.0, 2.0]])
        self.assertEqual(int(np.argmax(score.rrf(A, B))), 1)  # rank 0+1 beats 1+2 and 2+0... tie-free here
        run = score.run_of(A, [{"_id": "q"}], ["a", "b", "c"], {"q": ["a"]})
        self.assertEqual(run, {"q": ["b", "c"]})

    def test_gold_items(self):
        corpus = [{"_id": d} for d in "abcd"]
        queries = [{"_id": "q2"}, {"_id": "q1"}, {"_id": "q3"}]
        ids, items = common.gold_items(corpus, queries, {"q1": ["a"]}, {"q1": {"b": 1, "c": 0}, "q2": {"d": 2}})
        self.assertEqual(ids, list("abcd"))
        self.assertEqual([it["qid"] for it in items], ["q1", "q2"])  # sorted; q3 has no gold
        self.assertEqual(items[0]["gold"], {1})
        self.assertEqual(items[0]["ban"].tolist(), [0])
        self.assertEqual(items[1]["qi"], 0)


def toy(n=600, dim=16, clusters=20, seed=0):
    """A corpus of tight author clusters: the loop should find more same-cluster docs than the cascade."""
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((clusters, dim))
    lab = np.arange(n) % clusters
    X = centers[lab] + 0.9 * rng.standard_normal((n, dim))
    X = (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)
    ids = [f"d{i}" for i in range(n)]
    items = []
    for qi, qd in enumerate(range(0, 2 * clusters)):  # each query is a corpus doc, banned from its own results
        gold = {int(i) for i in np.flatnonzero(lab == lab[qd]) if i != qd}
        items.append({"qid": f"q{qi:02d}", "qi": qi, "rel": {ids[g]: 1 for g in gold}, "gold": gold,
                      "ban": np.array([qd])})
    Qe = X[[it["ban"][0] for it in items]]
    return ids, X, Qe, items


class LoopMechanics(unittest.TestCase):
    def setUp(self):
        self.ids, self.X, self.Qe, self.items = toy()

    def test_oracle_invariants(self):
        orc = S.Oracle(self.items[0], len(self.ids), 50, 0.0, 0.0)
        self.assertEqual(orc([1, 2]), [int(1 in self.items[0]["gold"]), int(2 in self.items[0]["gold"])])
        with self.assertRaises(AssertionError):
            orc([1])  # asked twice
        with self.assertRaises(AssertionError):
            orc([int(self.items[0]["ban"][0])])  # banned
        with self.assertRaises(AssertionError):
            orc(list(range(3, 60)))  # over budget

    def test_ranking_order(self):
        it = self.items[0]
        run = S.Run("rocchio", {"alpha": None, "beta": 2, "gamma": 1}, it, self.X, self.Qe, True)
        docs = run.pick(0)
        ys = [int(d in it["gold"]) for d in docs]
        run.observe(docs, ys)
        r = run.ranking(self.ids, k=len(self.ids))
        pos = [self.ids[d] for d, y in zip(docs, ys) if y]
        neg = [self.ids[d] for d, y in zip(docs, ys) if not y]
        self.assertEqual(set(r[: len(pos)]), set(pos))  # verified positives first
        self.assertEqual(set(r[-len(neg):]), set(neg))  # verified negatives last
        self.assertNotIn(self.ids[it["ban"][0]], r)

    def test_feedback_beats_cascade_on_clustered_data(self):
        base = S.simulate("cascade", {"alpha": None}, self.items, self.ids, self.X, self.Qe, True)
        loop = S.simulate("rocchio", {"alpha": None, "beta": 2, "gamma": 1}, self.items, self.ids, self.X, self.Qe, True)
        self.assertGreater(S.mean_at(loop, 2, 2), S.mean_at(base, 2, 2))  # gold found within 50 judgments

    def test_transform_cache_is_per_matrix(self):
        ids, X2, Q2, _ = toy(seed=1)
        a = S.transform(self.X, self.Qe, None)[0]
        b = S.transform(X2, Q2, None)[0]
        self.assertFalse(np.array_equal(a, b))


class FakeBackend:
    name = "fake"

    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        r = self.replies.pop(0)
        return r(prompt) if callable(r) else r


def all_yes(prompt):
    k = int(prompt.split(" CANDIDATE passages")[0].rsplit(" ", 1)[1])
    return V.Reply(json.dumps({"items": [{"id": j, "same_author": True} for j in range(1, k + 1)]}), True, 0.01)


class Fast(V.Verifier):
    ATTEMPTS = 2

    @staticmethod
    def backoff(attempt):
        return 0


class Verifier(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "cache.jsonl"
        self.text = {d: f"text of {d}" for d in "abcde"}

    def tearDown(self):
        self.tmp.cleanup()

    def test_cache_and_resume(self):
        fb = FakeBackend([all_yes])
        v = Fast(self.path, 1.0, fb)
        self.assertEqual(v.judge("q", "query", ["a", "b", "c"], self.text), [1, 1, 1])
        self.assertEqual(v.judge("q", "query", ["c", "a"], self.text), [1, 1])  # cached: no second call
        self.assertEqual(len(fb.prompts), 1)
        v2 = Fast(self.path, 1.0, FakeBackend([]))  # reload from disk; any call would fail
        self.assertEqual(v2.judge("q", "query", ["b"], self.text), [1])
        self.assertAlmostEqual(v2.cost, 0.01)
        self.assertEqual(json.loads(self.path.read_text())["backend"], "fake")

    def test_budget_cap(self):
        v = Fast(self.path, 0.0, FakeBackend([all_yes]))
        with self.assertRaises(V.BudgetExceeded):
            v.judge("q", "query", ["a"], self.text)

    def test_retry_counts_wasted_cost(self):
        bad = V.Reply(json.dumps({"items": [{"id": 1, "same_author": True}]}), True, 0.02)  # 1 verdict for 2 docs
        v = Fast(self.path, 1.0, FakeBackend([bad, all_yes]))
        self.assertEqual(v.judge("q", "query", ["a", "b"], self.text), [1, 1])
        self.assertAlmostEqual(v.wasted, 0.02)
        self.assertAlmostEqual(v.cost, 0.03)

    def test_incomplete_reply_is_not_accepted(self):
        cut = V.Reply(json.dumps({"items": [{"id": 1, "same_author": True}]}), False, 0.01)
        v = Fast(self.path, 1.0, FakeBackend([cut, cut]))
        with self.assertRaises(RuntimeError):
            v.judge("q", "query", ["a"], self.text)
        self.assertFalse(self.path.exists())

    def test_candidate_order_is_deterministic_and_rank_free(self):
        f1, f2 = FakeBackend([all_yes]), FakeBackend([all_yes])
        Fast(self.path, 1.0, f1).judge("q", "query", ["e", "d", "c", "b", "a"], self.text)
        Fast(Path(self.tmp.name) / "other.jsonl", 1.0, f2).judge("q", "query", ["a", "b", "c", "d", "e"], self.text)
        self.assertEqual(f1.prompts, f2.prompts)


class Offline(Fast):
    """Cache-only verifier: any verdict not in the cache is an error."""
    ATTEMPTS = 1

    def __init__(self, path):
        super().__init__(path, float("inf"), FakeBackend([]))


def replay(test, items, arms, ids, X, Qe, cache, saved, text, qtext):
    v = Offline(cache)
    L.warm(arms, X, Qe)
    for it in items:
        got = L.process(it, arms, ids, X, Qe, v, qtext[it["qi"]], text)
        test.assertEqual(got, saved[it["qid"]], it["qid"])
    return L.score_all(items, saved, arms)


class Regression(unittest.TestCase):
    @unittest.skipUnless(have("data/writing/qrels.tsv", "runs/writing/luar_doc_emb.npy"), "real data or LUAR embeddings missing")
    def test_first_stage_real(self):
        corpus, queries, ex = common.load(REAL)
        X, Qe = common.load_embeddings("luar", REAL)
        e = common.evaluate(score.run_of(Qe @ X.T, queries, [d["_id"] for d in corpus], ex), task=REAL)
        self.assertEqual((e["n"], round(e["ndcg@10"], 3), round(e["recall@100"], 3)), (512, 0.207, 0.376))

    @unittest.skipUnless(have("data/writing/qrels.tsv", "runs/writing/luar_doc_emb.npy",
                              "runs/writing/qac_live_final.jsonl", "runs/writing/qac_live_final_queries.jsonl"),
                         "real-query run artifacts missing")
    def test_replay_real_holdout(self):
        ids, X, Qe, order, text, qtext = L.data_real(REAL)
        done = {r["qid"]: r["arms"] for r in common.read_jsonl(ROOT / "runs/writing/qac_live_final_queries.jsonl")}
        items = [it for it in order if it["qid"] in done]
        self.assertEqual([it["qid"] for it in items], [it["qid"] for it in order[: len(items)]])  # a prefix
        sc = replay(self, items, L.arms_of(L.frozen_config()), ids, X, Qe,
                    ROOT / "runs/writing/qac_live_final.jsonl", done, text, qtext)
        if len(items) == 144:  # the run as reported in docs/verifier_feedback.md
            self.assertEqual(round(S.mean_at(sc["cascade"], 2), 3), 0.408)
            self.assertEqual(round(S.mean_at(sc["loop"], 2), 3), 0.607)

    @unittest.skipUnless(have("data/writing_synth2/corpus.jsonl", "runs/writing_synth2/luar_doc_emb.npy",
                              "runs/writing_synth2/qac_live_eval.json", "runs/writing_synth2/qac_live_eval.jsonl"),
                         "synthetic live-run artifacts missing")
    def test_replay_synthetic_eval(self):
        ids, X, Qe, tune, ev, text, qtext = L.data()
        saved = common.read_json(ROOT / "runs/writing_synth2/qac_live_eval.json")
        sc = replay(self, ev, L.arms_of(saved["config"]), ids, X, Qe,
                    ROOT / "runs/writing_synth2/qac_live_eval.jsonl", saved["results"], text, qtext)
        self.assertEqual(round(S.mean_at(sc["cascade"], 2), 3), 0.410)
        self.assertEqual(round(S.mean_at(sc["loop"], 2), 3), 0.479)

    @unittest.skipUnless(have("data/writing_synth2/corpus.jsonl", "runs/writing_synth2/luar_doc_emb.npy",
                              "runs/writing_synth2/qac_sim_luar.json"), "simulation artifacts missing")
    def test_simulation_eval(self):
        ids, X, Qe, tune, ev = S.setup("luar")
        saved = common.read_json(ROOT / "runs/writing_synth2/qac_sim_luar.json")
        for m in ("cascade", "rocchio"):
            res = S.simulate(m, saved["chosen"][m], ev, ids, X, Qe, S.QUERY_IS_DOC)
            self.assertEqual(json.loads(json.dumps(res)), saved["eval"][m], m)


    @unittest.skipUnless(have("data/writing_synth2/corpus.jsonl", "runs/writing_synth2/luar_doc_emb.npy",
                              "runs/writing_synth2/style_doc_emb.npy", "results/rocchio_lab_noise.json"),
                         "style embeddings or the fitted noise model missing")
    def test_robust_rocchio_matches_lab(self):
        """feedback.RobustRocchio (the live arm) makes the same choices as rocchio_lab.py's candidate B."""
        import zlib
        import feedback as F
        import rocchio_lab as LB
        D = LB.Data()
        ids, X, Qe, tune, ev = S.setup("luar")
        Xs, Qs = common.load_embeddings("style")
        hp = F.CANDIDATE_B
        cfg = dict(LB.FROZEN, **{k: (tuple(v) if k == "schedule" else v) for k, v in hp.items()})
        noise = LB.Noise(D, "confusion", 0)
        lab = LB.evaluate(D, cfg, "eval", "confusion", (0,))[:, 0]
        for it_lab, it, want in zip(D.sets["eval"], ev, lab):
            r = F.RobustRocchio(hp, it, X, Qe, Xs, Qs)
            for t in range(len(r.schedule)):
                docs = r.pick(t)
                r.observe(docs, noise.verdicts(zlib.crc32(it["qid"].encode()), it_lab, docs).tolist())
            got = LB.metrics(np.array(r.ranking(list(range(len(ids))))), it_lab["gold"])[0]
            self.assertAlmostEqual(got, want, places=12, msg=it["qid"])


if __name__ == "__main__":
    unittest.main()
