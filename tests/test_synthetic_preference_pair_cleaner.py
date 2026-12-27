"""Unit tests for synthetic-preference-pair-cleaner."""
import io
import json
import unittest
from contextlib import redirect_stdout

from synthetic_preference_pair_cleaner import (
    CleanerError,
    CleanerPolicy,
    PreferencePair,
    clean_preference_dataset,
)
from synthetic_preference_pair_cleaner.cli import main as cli_main


class TestSyntheticPreferencePairCleaner(unittest.TestCase):
    def test_keeps_clean_balanced_pairs(self) -> None:
        pairs = [
            PreferencePair("p1", "What is DNS?", "DNS maps domain names to IP addresses.", "DNS stores HTML pages.", 0.9, 0.1),
            PreferencePair("p2", "What is TLS?", "TLS encrypts transport connections.", "TLS compresses PNG images.", 0.85, 0.2),
        ]
        report = clean_preference_dataset(pairs)
        self.assertEqual(report.clean_count, 2)
        self.assertEqual(report.quarantined_count, 0)

    def test_flags_length_ratio_bias_and_inverted_margin(self) -> None:
        pairs = [
            PreferencePair("p1", "Explain caching", "Short answer", "Very verbose response " * 10, 0.1, 0.8),
        ]
        report = clean_preference_dataset(pairs, CleanerPolicy(max_length_ratio=2.5))
        self.assertEqual(report.quarantined_count, 1)
        codes = report.quarantined[0].codes
        self.assertIn("length_ratio_bias", codes)
        self.assertIn("inverted_reward_margin", codes)

    def test_detects_template_refusal_skew(self) -> None:
        pairs = [
            PreferencePair("p1", "Write script", "As an AI language model, I cannot assist with that.", "Use subprocess.run safely."),
        ]
        report = clean_preference_dataset(pairs)
        self.assertEqual(report.chosen_refusal_count, 1)
        self.assertIn("template_refusal_skew", report.quarantined[0].codes)

    def test_detects_exact_and_near_duplicates_and_split_leakage(self) -> None:
        pairs = [
            PreferencePair("p1", "How to optimize SQL queries with indexes?", "Add composite B-tree index on filter columns.", "Scan full table.", split="train"),
            PreferencePair("p2", "How to optimize SQL queries with indexes?", "Add composite B-tree index on filter columns.", "Scan full table.", split="train"),
            PreferencePair("p3", "How to optimize SQL queries with indexes now?", "Create composite index on filter keys.", "Read every row.", split="eval"),
        ]
        report = clean_preference_dataset(pairs, CleanerPolicy(near_dup_jaccard=0.75))
        self.assertIn("exact_duplicate", report.issue_counts)
        self.assertIn("train_eval_prompt_leakage", report.issue_counts)

    def test_detects_identical_chosen_and_rejected(self) -> None:
        pairs = [PreferencePair("p1", "Prompt one", "Same response text.", "Same response text.")]
        report = clean_preference_dataset(pairs)
        self.assertIn("identical_chosen_rejected", report.quarantined[0].codes)

    def test_error_handling_for_empty_dataset_and_bad_policy(self) -> None:
        with self.assertRaises(CleanerError):
            clean_preference_dataset([])
        with self.assertRaises(CleanerError):
            CleanerPolicy(max_length_ratio=0.9)

    def test_cli_demo_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--demo", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["demo"])
        self.assertGreater(data["report"]["quarantined_count"], 0)


if __name__ == "__main__":
    unittest.main()
