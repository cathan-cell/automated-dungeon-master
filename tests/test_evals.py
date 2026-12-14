"""Unit tests for the automated golden evaluation suite."""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from automated_dungeon_master import eval_runner

_GOLDEN_PATH = (
    pathlib.Path(__file__).resolve().parents[1] / "evals" / "golden_dataset.json"
)


class GoldenEvalsTest(unittest.TestCase):

    def test_golden_dataset_achieves_100_percent_pass_rate(self):
        report = eval_runner.run_golden_evals(_GOLDEN_PATH)
        self.assertGreaterEqual(report.total_cases, 10)
        self.assertEqual(report.total_cases, report.passed_cases)
        self.assertEqual(1.0, report.pass_rate)
        self.assertIn("encounter_math", report.category_scores)
        self.assertIn("agent_workflow", report.category_scores)
        self.assertIn("memory", report.category_scores)
        self.assertIn("hitl_guardrail", report.category_scores)
        self.assertIn("observability", report.category_scores)

    def test_eval_cli_writes_json_report_and_returns_zero(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = pathlib.Path(tmp_dir) / "eval_report.json"
            exit_code = eval_runner.main(
                [
                    "--dataset",
                    str(_GOLDEN_PATH),
                    "--min-pass-rate",
                    "1.0",
                    "--json-out",
                    str(out_path),
                ]
            )
            self.assertEqual(0, exit_code)
            parsed = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(1.0, parsed["pass_rate"])


if __name__ == "__main__":
    unittest.main()
