"""PHASE 5 verification: real Comparison integration.

Run from ``streamlit_app``::

    python -m unittest tests.test_phase5_comparison -v

The comparison table is built from the *stored* attempt record produced by
Phase 4A/4B (``state.current_results()``), never from sample data and never by
re-running an algorithm. ``build_comparison`` is a pure function over that
record, so most cases are checked directly by hand-crafting the stored result
shape. One case drives a real Greedy execution through ``backend_bridge`` to
confirm the end-to-end path and the stale-dataset guard.
"""
from __future__ import annotations

import sys
import unittest
from datetime import date, time
from pathlib import Path
from unittest import mock

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import backend_bridge  # noqa: E402
from views.comparison import _best_columns, _render_cell, build_comparison  # noqa: E402

UNAVAILABLE = backend_bridge.UNAVAILABLE
HARD_LABELS = backend_bridge.HARD_CONSTRAINT_LABELS
TOTAL_HARD = "Total hard-constraint violations"
COMPARISON_PAGE = APP_DIR / "views" / "comparison.py"

GREEDY = "GreedyBaseline"
GA = "GeneticAlgorithm"
MA = "MemeticAlgorithm"
L_GREEDY = "Greedy baseline"
L_GA = "Genetic Algorithm"
L_MA = "Memetic Algorithm"

_TINY = {"s_pop": 8, "s_gen": 5, "s_mut": 15, "s_local": 5}


def _wizard_state(**overrides):
    """A small, fully valid Create-wizard state (4 teams -> single round robin)."""
    state = {
        "t_format": "Round robin",
        "t_name": "Comparison Cup",
        "t_sport": "Basketball",
        "t_tz": "UTC−05:00 Eastern Time",
        "t_duration": 60,
        "t_buffer": 15,
        "t_notes": "",
        "teams": ["Alpha", "Beta", "Gamma", "Delta"],
        "venues": [{"name": "Arena", "courts": 2, "hours": "08:00–18:00", "available": True}],
        "d_start": date(2025, 6, 14),
        "d_end": date(2025, 6, 18),
        "d_open": time(9, 0),
        "d_close": time(18, 0),
        "pref_rest": 90,
        "pref_rest_on": True,
    }
    state.update(overrides)
    return state


def _result(name, *, feasible=True, fitness=None, soft_penalty=None, h_total=None,
            hard_extra=None, execution_time=1.0, metrics=None):
    """A stored ``AlgorithmExecutionResult.to_dict()``-shaped dictionary."""
    hard = {}
    if h_total is not None:
        hard["H_total"] = h_total
    if hard_extra:
        hard.update(hard_extra)
    return {
        "algorithm_name": name,
        "succeeded": True,
        "best_schedule": [{"match_id": "M1"}],
        "fitness": fitness,
        "feasible": feasible,
        "hard_constraints": hard,
        "soft_penalty": soft_penalty,
        "execution_time": execution_time,
        "metrics": metrics or {},
    }


def _record(order, results, failures=None, algorithm="BOTH"):
    """A stored attempt record as produced by ``execute_selection``."""
    return {
        "dataset_key": "K1",
        "dataset_name": "Comparison Cup",
        "run_id": "R-1",
        "run_number": 1,
        "algorithm": algorithm,
        "order": list(order),
        "configs": {},
        "duration": 1.0,
        "results": results,
        "failures": failures or {},
        "status": "succeeded" if results and not failures else "partial" if results else "failed",
    }


def _rows(frame):
    """Metric label -> row, for readable assertions."""
    return {row["Metric"]: row for _, row in frame.iterrows()}


def _row_index(frame, label):
    return list(frame["Metric"]).index(label)


def _highlighted(best, label, column):
    return (label, column) in {(idx, col) for idx, col in best}


class Phase5ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.api = backend_bridge.get_backend_api()
        self.session: dict = {}

    def tearDown(self):
        backend_bridge.cleanup_upload_root(self.session.get("active_upload_root"))

    # --- 1 / 2 / 3: single-algorithm attempts --------------------------------

    def test_01_greedy_only_shows_its_result_without_comparison(self):  # Test 1
        record = _record([GREEDY], {GREEDY: _result(GREEDY, fitness=5.0, soft_penalty=2.0, h_total=0)})
        frame, best, names = build_comparison(record)

        self.assertEqual(names, [GREEDY])
        self.assertEqual(list(frame.columns), ["Metric", L_GREEDY, "Better when"])
        self.assertEqual(_rows(frame)["Fitness"][L_GREEDY], "5")
        # One algorithm means no cross-algorithm comparison, so nothing is ranked.
        self.assertEqual(best, set())

    def test_02_ga_only_shows_its_result_without_comparison(self):  # Test 2
        record = _record([GA], {GA: _result(GA, fitness=7.5, soft_penalty=1.0, h_total=0)},
                         algorithm="GA")
        frame, best, names = build_comparison(record)

        self.assertEqual(names, [GA])
        self.assertEqual(list(frame.columns), ["Metric", L_GA, "Better when"])
        self.assertEqual(_rows(frame)["Fitness"][L_GA], "7.5")
        self.assertEqual(best, set())

    def test_03_ma_only_shows_its_result_without_comparison(self):  # Test 3
        record = _record([MA], {MA: _result(MA, fitness=3.0, soft_penalty=0.0, h_total=0)},
                         algorithm="MA")
        frame, best, names = build_comparison(record)

        self.assertEqual(names, [MA])
        self.assertEqual(list(frame.columns), ["Metric", L_MA, "Better when"])
        # A genuine zero is kept, and with one algorithm nothing is ranked.
        self.assertEqual(_rows(frame)["Soft penalty"][L_MA], "0")
        self.assertEqual(best, set())

    # --- 4: BOTH with three successful results -------------------------------

    def test_04_both_compares_three_independent_results(self):  # Test 4
        results = {
            GREEDY: _result(GREEDY, fitness=10.0, soft_penalty=4.0, h_total=0, execution_time=0.5,
                            metrics={"nodes_expanded": 100}),
            GA: _result(GA, fitness=6.0, soft_penalty=1.0, h_total=0, execution_time=3.0,
                        metrics={"generations": 50}),
            MA: _result(MA, fitness=4.0, soft_penalty=0.5, h_total=0, execution_time=5.0,
                        metrics={"generations": 50}),
        }
        frame, best, names = build_comparison(_record([GREEDY, GA, MA], results))

        self.assertEqual(names, [GREEDY, GA, MA])
        self.assertEqual(list(frame.columns), ["Metric", L_GREEDY, L_GA, L_MA, "Better when"])

        # Lower is better: the minimum fitness/soft penalty is highlighted.
        self.assertTrue(_highlighted(best, _row_index(frame, "Fitness"), L_MA))
        self.assertFalse(_highlighted(best, _row_index(frame, "Fitness"), L_GREEDY))
        self.assertTrue(_highlighted(best, _row_index(frame, "Soft penalty"), L_MA))
        # All feasible -> every algorithm highlighted on the feasibility row.
        feas = _row_index(frame, "Feasible")
        for label in (L_GREEDY, L_GA, L_MA):
            self.assertTrue(_highlighted(best, feas, label))
        # Informational rows are shown but never ranked.
        self.assertFalse(any(idx == _row_index(frame, "Execution time (s)") for idx, _ in best))
        self.assertFalse(any(idx == _row_index(frame, "generations") for idx, _ in best))
        self.assertFalse(any(idx == _row_index(frame, "nodes_expanded") for idx, _ in best))

        rows = _rows(frame)
        self.assertEqual(rows["Fitness"]["Better when"], "Lower is better")
        self.assertEqual(rows["Feasible"]["Better when"], "Yes is better")
        self.assertEqual(rows["Execution time (s)"]["Better when"], "Informational")

    # --- 5: partial and fully failed attempts --------------------------------

    def test_05_partial_success_excludes_failed_algorithm(self):  # Test 5
        results = {
            GREEDY: _result(GREEDY, fitness=9.0, soft_penalty=3.0, h_total=0),
            MA: _result(MA, fitness=2.0, soft_penalty=0.5, h_total=0),
        }
        record = _record([GREEDY, GA, MA], results, failures={GA: "GeneticAlgorithm crashed"})
        frame, best, names = build_comparison(record)

        self.assertEqual(names, [GREEDY, MA])
        self.assertNotIn(L_GA, list(frame.columns))
        # The two successes are still compared against each other.
        self.assertTrue(_highlighted(best, _row_index(frame, "Fitness"), L_MA))

    def test_06_fully_failed_attempt_has_no_columns(self):  # Test 6
        record = _record([GREEDY, GA, MA], {},
                         failures={GREEDY: "boom", GA: "boom", MA: "boom"})
        frame, best, names = build_comparison(record)

        self.assertEqual(names, [])
        self.assertEqual(list(frame.columns), ["Metric", "Better when"])
        self.assertEqual(best, set())

    # --- 6: missing metrics versus genuine zero ------------------------------

    def test_07_missing_value_is_unavailable_and_zero_is_kept(self):  # Test 6/8
        results = {
            GREEDY: _result(GREEDY, fitness=1.0, soft_penalty=0.0, h_total=0),
            GA: _result(GA, fitness=1.0, soft_penalty=None, h_total=0),
        }
        frame, best, names = build_comparison(_record([GREEDY, GA], results))
        rows = _rows(frame)

        # A genuine zero stays a zero; a missing value is never reported as zero.
        self.assertEqual(rows["Soft penalty"][L_GREEDY], "0")
        self.assertEqual(rows["Soft penalty"][L_GA], UNAVAILABLE)
        # Only one algorithm reports a soft penalty, so that row is not ranked.
        soft = _row_index(frame, "Soft penalty")
        self.assertFalse(any(idx == soft for idx, _ in best))
        # Two genuine zeros tie, so both are the better value — zeros are not lost.
        h = _row_index(frame, TOTAL_HARD)
        self.assertTrue(_highlighted(best, h, L_GREEDY))
        self.assertTrue(_highlighted(best, h, L_GA))

    # --- 7: metric mapping ---------------------------------------------------

    def test_08_fitness_feasibility_time_penalty_mapping(self):  # Test 7
        record = _record([GREEDY], {GREEDY: _result(
            GREEDY, feasible=False, fitness=12.5, soft_penalty=3.25, h_total=1, execution_time=2.5)})
        rows = _rows(build_comparison(record)[0])

        self.assertEqual(rows["Feasible"][L_GREEDY], "No")
        self.assertEqual(rows["Fitness"][L_GREEDY], "12.5")
        self.assertEqual(rows["Soft penalty"][L_GREEDY], "3.25")
        self.assertEqual(rows[TOTAL_HARD][L_GREEDY], "1")
        self.assertEqual(rows["Execution time (s)"][L_GREEDY], "2.5")

    def test_08b_render_cell_reports_boolean_and_missing_honestly(self):  # Test 7
        self.assertEqual(_render_cell("feasible", None), UNAVAILABLE)
        self.assertEqual(_render_cell("feasible", True), "Yes")
        self.assertEqual(_render_cell("feasible", False), "No")
        self.assertEqual(_render_cell("number", 0), "0")
        self.assertEqual(_render_cell("number", None), UNAVAILABLE)

    # --- 8: hard-constraint mapping ------------------------------------------

    def test_09_hard_constraints_are_mapped_when_reported(self):  # Test 8
        hard = {"H_total": 3, "H1": 0, "H2": 1, "H3": 0, "H4": 0, "H5": 0, "H6": 2, "status": "ok"}
        record = _record([GREEDY], {GREEDY: _result(GREEDY, h_total=3, hard_extra=hard)})
        rows = _rows(build_comparison(record)[0])

        # The backend's internal H-codes stay the data keys, but every reported
        # constraint is shown under its descriptive name.
        for key in ("H1", "H2", "H3", "H4", "H5", "H6"):
            self.assertIn(HARD_LABELS[key], rows, f"{key} present in the result must be shown")
        self.assertEqual(rows[HARD_LABELS["H2"]][L_GREEDY], "1")
        self.assertEqual(rows[HARD_LABELS["H6"]][L_GREEDY], "2")
        self.assertEqual(rows[TOTAL_HARD][L_GREEDY], "3")

    def test_09b_unreported_hard_keys_are_absent(self):  # Test 8
        # Only H1 is reported anywhere: the other keys must not appear as rows.
        record = _record([GREEDY], {GREEDY: _result(GREEDY, hard_extra={"H_total": 1, "H1": 1})})
        rows = _rows(build_comparison(record)[0])

        self.assertIn(HARD_LABELS["H1"], rows)
        for key in ("H2", "H3", "H4", "H5", "H6"):
            self.assertNotIn(HARD_LABELS[key], rows)

    # --- 9: no ranking with missing or incomparable values -------------------

    def test_10_no_ranking_when_values_are_missing_or_incomparable(self):  # Test 9
        # A single reported value cannot be ranked...
        self.assertEqual(_best_columns("number", "Lower is better", [1.0, None]), [])
        # ...an informational row is never ranked...
        self.assertEqual(_best_columns("number", "Informational", [1.0, 2.0]), [])
        # ...and a genuine tie highlights the (shared) better value.
        self.assertEqual(_best_columns("number", "Lower is better", [2.0, 2.0]), [0, 1])

    # --- 10: stale dataset results are not displayed -------------------------

    def test_11_stale_dataset_results_are_not_displayed(self):  # Test 10
        session = self.session
        activated, error = backend_bridge.activate_created_dataset(session, _wizard_state())
        self.assertTrue(activated, error)
        session.update({"algorithm": "Greedy", "run_counter": 0, "gen_requested": False,
                        "results": None, "last_run": None, "selected_schedule": None, **_TINY})

        record = backend_bridge.execute_selection(session)
        self.assertEqual(record["status"], "succeeded", record.get("failures"))
        self.assertIsNotNone(backend_bridge.current_results(session))

        # The comparison is built from the stored record for the active dataset.
        frame, _best, names = build_comparison(backend_bridge.current_results(session))
        self.assertEqual(names, [GREEDY])

        # Switching dataset makes the stored attempt stale: it is not reported.
        switched, error = backend_bridge.activate_created_dataset(
            session, _wizard_state(teams=["A", "B", "C"]))
        self.assertTrue(switched, error)
        self.assertIsNone(backend_bridge.current_results(session))

    # --- 11 / 12: navigation safety and no sample constants ------------------

    def test_12_comparison_page_never_executes_an_algorithm(self):  # Test 11
        source = COMPARISON_PAGE.read_text(encoding="utf-8")
        for forbidden in ("execute_selection", "run_greedy", "run_genetic", "run_memetic",
                          "request_generation", "consume_generation_request"):
            self.assertNotIn(forbidden, source, f"Comparison must never reach '{forbidden}'")
        # It reads the stored attempt through the read-only accessor only.
        self.assertIn("current_results", source)

    def test_13_comparison_page_uses_no_sample_constants(self):  # Test 12
        source = COMPARISON_PAGE.read_text(encoding="utf-8")
        self.assertNotIn("SEASON_COMPARISON", source)
        self.assertNotIn("MATCHES", source)
        self.assertNotIn("demo_notice", source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
