"""Regression checks for preserving completed experiment artifacts."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dense_sketch_control import merge_model_result
import summarize_sketch_control


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.settings = {"dtype": "torch.float16", "prefixes": {"queries": "query: "}}
        self.previous = {**self.settings, "variants": {
            "baseline": {"metrics": {"ndcg@10": .14}},
            "problem": {"metrics": {"ndcg@10": .16}},
            "sketch": {"metrics": {"ndcg@10": .19}}},
            "sketch_vs_problem": {"old": True}}

    def test_selective_rerun_keeps_other_completed_variants(self):
        original = copy.deepcopy(self.previous)
        result = merge_model_result(self.previous, self.settings, ["sketch"])
        result["variants"]["sketch"] = {"metrics": {"ndcg@10": .20}}
        self.assertEqual(result["variants"]["baseline"], original["variants"]["baseline"])
        self.assertEqual(result["variants"]["problem"], original["variants"]["problem"])
        self.assertEqual(self.previous, original)
        self.assertNotIn("sketch_vs_problem", result)

    def test_selective_rerun_rejects_mixed_precision(self):
        settings = {**self.settings, "dtype": "torch.bfloat16"}
        with self.assertRaisesRegex(ValueError, "rerun all three"):
            merge_model_result(self.previous, settings, ["sketch"])

    def test_full_precision_change_starts_a_new_model_record(self):
        settings = {**self.settings, "dtype": "torch.bfloat16"}
        result = merge_model_result(self.previous, settings, ["baseline", "problem", "sketch"])
        self.assertEqual(result["variants"], {})


class PublicationTests(unittest.TestCase):
    def assert_incomplete_preserves_archive(self, models):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "results"
            results.mkdir()
            (results / "sketch_control.json").write_text(json.dumps({"models": models}))
            archive = results / "sketch_control_runs.json.gz"
            archive.write_bytes(b"existing published archive")
            with patch.object(summarize_sketch_control, "ROOT", root):
                with self.assertRaises(ValueError):
                    summarize_sketch_control.main()
            self.assertEqual(archive.read_bytes(), b"existing published archive")
            self.assertFalse((results / "sketch_control_analysis.json").exists())

    def test_missing_model_cannot_replace_published_archive(self):
        self.assert_incomplete_preserves_archive({"qwen": {"variants": {}}})

    def test_missing_variant_cannot_replace_published_archive(self):
        complete = {"variants": {mode: {} for mode in ("baseline", "problem", "sketch")}}
        self.assert_incomplete_preserves_archive({"qwen": complete,
                                                "obliq": {"variants": {"baseline": {}}}})


if __name__ == "__main__":
    unittest.main()
