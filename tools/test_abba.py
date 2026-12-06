"""Test public CLI and rejections on a small synthetic timing receipt."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from abba import ORDER, PINS, SETUP_PHASES, summarize


def fixture():
    return {"schema_version": 1, "change": "batch equivalent tiles",
            "max_eval_loss_regression": 0.02, "trials": [
        {"arm": arm, "run_id": f"run-{i}", "variant": arm + "-digest",
         "pins": {p: p + "-pin" for p in PINS}, "all_ranks_synchronized": True,
         "window": {"updates": 2, "input_positions": 1000, "applied_targets": 800,
                    "elapsed_s": seconds},
         "outside_window_s": {p: None for p in SETUP_PHASES}, "eval_loss": 5.0}
        for i, (arm, seconds) in enumerate(zip(ORDER, (10, 8, 8, 10)))
    ]}


class AbbaTests(unittest.TestCase):
    def test_cli_uses_applied_targets_and_reports_regression_separately(self):
        receipt = fixture()
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "abba.json"

            def run():
                path.write_text(json.dumps(receipt), encoding="utf-8")
                return subprocess.run(
                    [sys.executable, str(Path(__file__).with_name("abba.py")), str(path)],
                    check=False, capture_output=True, text=True,
                )

            complete = run()
            self.assertEqual(complete.returncode, 0, complete.stderr)
            result = json.loads(complete.stdout)
            self.assertEqual(result["stock_median_applied_targets_per_s"], 80)
            self.assertEqual(result["candidate_median_applied_targets_per_s"], 100)
            self.assertEqual(result["candidate_to_stock_ratio"], 1.25)
            receipt["trials"][1]["eval_loss"] = 5.05
            rejected = run()
            self.assertEqual(rejected.returncode, 2, rejected.stderr)
            self.assertFalse(json.loads(rejected.stdout)["passes_declared_loss_limit"])

    def test_refuses_unmatched_or_unmeasurable_trials(self):
        edits = [
            ("pins", "batch_stream", "different holdout"),
            ("window", "applied_targets", 799),
            ("window", "elapsed_s", float("nan")),
            ("window", "updates", True),
            ("outside_window_s", "checkpoint", -1),
        ]
        for group, field, value in edits:
            with self.subTest(field=field):
                receipt = fixture()
                receipt["trials"][1][group][field] = value
                with self.assertRaises(ValueError):
                    summarize(receipt)
        for field, value in (
            ("arm", "stock"), ("all_ranks_synchronized", False),
            ("run_id", "run-0"), ("variant", "other candidate"),
        ):
            with self.subTest(field=field):
                receipt = fixture()
                receipt["trials"][1][field] = value
                with self.assertRaises(ValueError):
                    summarize(receipt)
