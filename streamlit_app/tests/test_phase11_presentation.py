"""Focused presentation checks for Review, Generate, and Results pages."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from views import generate  # noqa: E402


class Phase11PresentationTests(unittest.TestCase):
    def test_dataset_key_and_run_id_are_hidden_only_from_requested_pages(self):
        review_source = (APP_DIR / "views" / "review.py").read_text(encoding="utf-8")
        generate_source = (APP_DIR / "views" / "generate.py").read_text(encoding="utf-8")
        results_source = (APP_DIR / "views" / "results.py").read_text(encoding="utf-8")
        bridge_source = (APP_DIR / "backend_bridge.py").read_text(encoding="utf-8")

        self.assertNotIn("Dataset key", review_source)
        self.assertIn("active_dataset_summary", review_source)
        self.assertNotIn("Run ID", generate_source)
        self.assertNotIn("Run ID", results_source)
        self.assertIn("_render_algorithm_metrics(metrics)", generate_source)
        self.assertNotIn('rows.append(("Metrics"', generate_source)
        self.assertIn('"run_id": run_id', bridge_source)

    def test_scalar_metrics_are_labeled_and_use_actual_values(self):
        metrics = {
            "generations_run": 120,
            "max_matches_per_team_per_day_limit": 3,
            "max_matches_per_team_per_day_observed": 2,
            "max_matches_per_team_per_day_violations": 0,
        }
        with mock.patch.object(generate, "section_label"), \
                mock.patch.object(generate, "key_values") as key_values, \
                mock.patch.object(generate.st, "dataframe") as dataframe:
            generate._render_algorithm_metrics(metrics)

        key_values.assert_called_once_with([
            ("Generations Run", "120"),
            ("Daily Match Limit", "3"),
            ("Maximum Matches per Team per Day", "2"),
            ("Teams Exceeding Daily Match Limit", "0"),
        ])
        dataframe.assert_not_called()

    def test_memetic_history_is_complete_sorted_and_displayed_as_integers(self):
        metrics = {
            "generations_run": 3,
            "total_evaluations": 27590,
            "ls_evaluations": 18150,
            "ls_improvements": 305,
            "ls_calls": 273,
            "ls_history": [
                {"generation": 2, "ls_calls": 2, "ls_evaluations": 150, "ls_improvements": 5},
                {"generation": 0, "ls_calls": 1, "ls_evaluations": 150, "ls_improvements": 22},
                {"generation": 1, "ls_calls": 2, "ls_evaluations": 150, "ls_improvements": 11},
            ],
        }
        with mock.patch.object(generate, "section_label"), \
                mock.patch.object(generate, "key_values") as key_values, \
                mock.patch.object(generate.st, "dataframe") as dataframe:
            generate._render_algorithm_metrics(metrics)

        summary = key_values.call_args.args[0]
        self.assertEqual(summary, [
            ("Generations Run", "3"),
            ("Total Evaluations", "27,590"),
            ("Local Search Evaluations", "18,150"),
            ("Local Search Improvements", "305"),
            ("Local Search Calls", "273"),
        ])
        frame = dataframe.call_args.args[0]
        self.assertEqual(list(frame.columns), [
            "Generation", "LS Calls", "LS Evaluations", "LS Improvements",
        ])
        self.assertEqual(frame["Generation"].tolist(), [0, 1, 2])
        self.assertEqual(frame["LS Improvements"].tolist(), [22, 11, 5])
        self.assertTrue(all(str(dtype).startswith("int") for dtype in frame.dtypes))
        self.assertEqual(len(frame), len(metrics["ls_history"]))
        self.assertEqual(dataframe.call_args.kwargs, {"hide_index": True, "width": "stretch"})

    def test_empty_greedy_metrics_do_not_invent_values(self):
        with mock.patch.object(generate, "section_label") as section_label, \
                mock.patch.object(generate, "key_values") as key_values, \
                mock.patch.object(generate.st, "dataframe") as dataframe:
            generate._render_algorithm_metrics({})

        section_label.assert_not_called()
        key_values.assert_not_called()
        dataframe.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
