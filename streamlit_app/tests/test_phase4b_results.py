"""PHASE 4B verification: real Results integration.

Run from ``streamlit_app``::

    python -m unittest tests.test_phase4b_results -v

The tests drive the real backend through ``backend_bridge`` using plain
dictionaries as session objects, so no Streamlit app starts and the project
datasets on disk are never modified. Mapping and metric-formatting behaviour is
checked directly; Greedy is executed for real on a small created dataset, while
the GA/MA/BOTH and failure scenarios use a stubbed runner where only the stored
result shape matters.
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

RESULTS_PAGE = APP_DIR / "views" / "results.py"

_TINY = {"s_pop": 8, "s_gen": 5, "s_mut": 15, "s_local": 5}

# A backend schedule row referencing identifiers that exist in the created
# dataset below (teams T01.., slot S1, venue V01).
_REAL_ROW = {"match_id": "M001", "round": 1, "team_a": "T01", "team_b": "T02",
             "date": "2025-06-14", "slot_id": "S1", "venue_id": "V01"}


def _wizard_state(**overrides):
    """A small, fully valid Create-wizard state (4 teams -> single round robin)."""
    state = {
        "t_format": "Round robin",
        "t_name": "Results Cup",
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


def _fake_result(api, name: str, schedule=None):
    """A minimal successful ``AlgorithmExecutionResult`` for routing/mapping tests."""
    return api.AlgorithmExecutionResult(
        algorithm_name=name, succeeded=True,
        best_schedule=[dict(_REAL_ROW)] if schedule is None else schedule,
        fitness=1.0, feasible=True, hard_constraints={}, soft_penalty=0.0,
        soft_components={}, fitness_result={}, execution_time=0.01,
        optimization_history=[], algorithm_config={}, metrics={}, raw_result=None)


def _lookups(session):
    context = session["backend_context"]
    data = context.data
    return (dict(zip(data["teams"]["team_id"], data["teams"]["team_name"])),
            dict(zip(data["time_slots"]["slot_id"], data["time_slots"]["start_time"])),
            dict(zip(data["venues"]["venue_id"], data["venues"]["venue_name"])))


class Phase4BResultsTests(unittest.TestCase):
    def setUp(self):
        self.api = backend_bridge.get_backend_api()
        self.session: dict = {}

    def tearDown(self):
        backend_bridge.cleanup_upload_root(self.session.get("active_upload_root"))

    def _session(self, algorithm: str) -> dict:
        session = self.session
        session.clear()
        activated, error = backend_bridge.activate_created_dataset(session, _wizard_state())
        self.assertTrue(activated, error)
        session["algorithm"] = algorithm
        session["run_counter"] = 0
        session["gen_requested"] = False
        session["results"] = None
        session["last_run"] = None
        session["selected_schedule"] = None
        session.update(_TINY)
        return session

    # --- 1 / 2: real rows map onto the display columns -----------------------

    def test_01_real_backend_rows_resolve_team_date_time_venue(self):  # Test 1
        session = self._session("Greedy")
        record = backend_bridge.execute_selection(session)
        self.assertEqual(record["status"], "succeeded", record.get("failures"))

        result = record["results"]["GreedyBaseline"]
        self.assertGreater(len(result["best_schedule"]), 0)

        teams, slots, venues = _lookups(session)
        rows = backend_bridge.schedule_display_rows(session["backend_context"], result["best_schedule"])
        self.assertEqual(len(rows), len(result["best_schedule"]))

        source = {row["match_id"]: row for row in result["best_schedule"]}
        for row in rows:
            src = source[row["Match"]]
            self.assertEqual(row["Team A"], teams[src["team_a"]])
            self.assertEqual(row["Team B"], teams[src["team_b"]])
            self.assertEqual(row["Time"], slots[src["slot_id"]])
            self.assertEqual(row["Venue"], venues[src["venue_id"]])
            self.assertEqual(row["Date"], date.fromisoformat(src["date"]).strftime("%a, %b %d, %Y"))

        # The session-level accessor returns the same mapping for the active result.
        via_session = backend_bridge.current_schedule_rows(session, "GreedyBaseline")
        self.assertEqual(via_session, rows)

    def test_02_missing_or_unmappable_values_are_unavailable(self):  # Test 2
        session = self._session("Greedy")
        context = session["backend_context"]
        unknown = [
            {"match_id": "MX", "team_a": "T99", "team_b": None,
             "date": "2025-06-14", "slot_id": "S99", "venue_id": "V99"},
            {"match_id": "MY", "team_a": "T01", "team_b": "T02",
             "date": None, "slot_id": "S1", "venue_id": "V01"},
        ]
        rows = {row["Match"]: row for row in backend_bridge.schedule_display_rows(context, unknown)}

        # An identifier that is present but unknown is never guessed...
        self.assertEqual(rows["MX"]["Team A"], backend_bridge.UNAVAILABLE)
        self.assertEqual(rows["MX"]["Team B"], backend_bridge.UNAVAILABLE)
        self.assertEqual(rows["MX"]["Time"], backend_bridge.UNAVAILABLE)
        self.assertEqual(rows["MX"]["Venue"], backend_bridge.UNAVAILABLE)
        self.assertEqual(rows["MX"]["Court"], backend_bridge.UNAVAILABLE)
        # ...and a missing date is reported as unavailable rather than invented.
        self.assertEqual(rows["MY"]["Date"], backend_bridge.UNAVAILABLE)

        teams, slots, venues = _lookups(session)
        self.assertEqual(rows["MY"]["Team A"], teams["T01"])
        self.assertEqual(rows["MY"]["Time"], slots["S1"])
        self.assertEqual(rows["MY"]["Venue"], venues["V01"])
        # The backend model has no separate court field, so it is always unavailable.
        self.assertEqual(rows["MY"]["Court"], backend_bridge.UNAVAILABLE)

    # --- 3: zero versus unavailable metrics ----------------------------------

    def test_03_zero_is_kept_and_missing_is_unavailable(self):  # Test 3
        self.assertEqual(backend_bridge.format_metric(0), "0")
        self.assertEqual(backend_bridge.format_metric(0.0), "0")
        self.assertEqual(backend_bridge.format_metric(12.5), "12.5")
        self.assertEqual(backend_bridge.format_metric(1234.5678), "1,234.57")
        self.assertEqual(backend_bridge.format_metric(None), backend_bridge.UNAVAILABLE)
        self.assertEqual(backend_bridge.format_seconds(0), "0.00 s")
        self.assertEqual(backend_bridge.format_seconds(None), backend_bridge.UNAVAILABLE)
        # A genuine zero must never be reported as unavailable.
        self.assertNotEqual(backend_bridge.format_metric(0), backend_bridge.UNAVAILABLE)

    # --- 4: Greedy / GA / MA / BOTH ------------------------------------------

    def test_04_individual_and_both_selections(self):  # Test 4
        singles = {"Greedy": "GreedyBaseline", "GA": "GeneticAlgorithm", "MA": "MemeticAlgorithm"}
        for code, backend_name in singles.items():
            with self.subTest(selection=code):
                session = self._session(code)
                with mock.patch.object(backend_bridge, "run_greedy",
                                       return_value=_fake_result(self.api, "GreedyBaseline")), \
                        mock.patch.object(backend_bridge, "run_genetic",
                                          return_value=_fake_result(self.api, "GeneticAlgorithm")), \
                        mock.patch.object(backend_bridge, "run_memetic",
                                          return_value=_fake_result(self.api, "MemeticAlgorithm")):
                    record = backend_bridge.execute_selection(session)

                self.assertEqual(record["order"], [backend_name])
                self.assertEqual(list(record["results"]), [backend_name])
                rows = backend_bridge.current_schedule_rows(session, backend_name)
                self.assertEqual(len(rows), 1)
                teams, _, _ = _lookups(session)
                self.assertEqual(rows[0]["Team A"], teams["T01"])
                # An algorithm that is not part of the result has no display rows.
                for other in singles.values():
                    if other != backend_name:
                        self.assertIsNone(backend_bridge.current_schedule_rows(session, other))

    def test_04b_both_keeps_three_separate_results(self):  # Test 4 (BOTH)
        session = self._session("BOTH")
        with mock.patch.object(backend_bridge, "run_greedy",
                               return_value=_fake_result(self.api, "GreedyBaseline")), \
                mock.patch.object(backend_bridge, "run_genetic",
                                  return_value=_fake_result(self.api, "GeneticAlgorithm")), \
                mock.patch.object(backend_bridge, "run_memetic",
                                  return_value=_fake_result(self.api, "MemeticAlgorithm")):
            record = backend_bridge.execute_selection(session)

        expected_order = ["GreedyBaseline", "GeneticAlgorithm", "MemeticAlgorithm"]
        self.assertEqual(record["order"], expected_order)
        # Three independent results — there is no fabricated combined schedule.
        self.assertEqual(list(record["results"]), expected_order)
        self.assertNotIn("BOTH", record["results"])
        for name in expected_order:
            self.assertIsNotNone(backend_bridge.current_schedule_rows(session, name))

    # --- 5: empty schedules and failed attempts ------------------------------

    def test_05_empty_schedule_is_empty_not_none(self):  # Test 5
        session = self._session("Greedy")
        with mock.patch.object(backend_bridge, "run_greedy",
                               return_value=_fake_result(self.api, "GreedyBaseline", schedule=[])):
            record = backend_bridge.execute_selection(session)
        self.assertEqual(record["status"], "succeeded")
        self.assertEqual(record["results"]["GreedyBaseline"]["best_schedule"], [])
        rows = backend_bridge.current_schedule_rows(session, "GreedyBaseline")
        self.assertIsNotNone(rows)
        self.assertEqual(rows, [])

    def test_05b_failed_attempt_yields_no_display_rows(self):  # Test 5 (failed)
        session = self._session("Greedy")
        with mock.patch.object(backend_bridge, "run_greedy", side_effect=RuntimeError("engine exploded")):
            record = backend_bridge.execute_selection(session)
        self.assertEqual(record["status"], "failed")
        self.assertIsNone(backend_bridge.current_results(session))
        self.assertIsNone(backend_bridge.current_schedule_rows(session, "GreedyBaseline"))

    # --- 6: stale dataset results are never displayed ------------------------

    def test_06_stale_dataset_results_are_hidden(self):  # Test 6
        session = self._session("Greedy")
        backend_bridge.execute_selection(session)
        self.assertIsNotNone(backend_bridge.current_results(session))
        self.assertIsNotNone(backend_bridge.current_schedule_rows(session, "GreedyBaseline"))

        switched, error = backend_bridge.activate_created_dataset(
            session, _wizard_state(teams=["A", "B", "C"]))
        self.assertTrue(switched, error)
        self.assertIsNone(backend_bridge.current_results(session))
        self.assertIsNone(backend_bridge.current_schedule_rows(session, "GreedyBaseline"))

    # --- 7 / 8: no execution, no sample constants ----------------------------

    def test_07_results_page_never_executes_an_algorithm(self):  # Test 7
        source = RESULTS_PAGE.read_text(encoding="utf-8")
        for forbidden in ("execute_selection", "run_greedy", "run_genetic", "run_memetic",
                          "request_generation", "consume_generation_request"):
            self.assertNotIn(forbidden, source, f"Results must never reach '{forbidden}'")
        # It reads the stored results through the read-only accessors.
        self.assertIn("current_results", source)
        self.assertIn("current_schedule_rows", source)

    def test_08_results_page_uses_no_sample_constants(self):  # Test 8
        source = RESULTS_PAGE.read_text(encoding="utf-8")
        self.assertNotIn("MATCHES", source)
        self.assertNotIn("SEASON_COMPARISON", source)
        self.assertNotIn("demo_notice", source)

        # schedule_df keeps its sample default for the still-sample pages...
        from components.schedule import COLUMNS, schedule_df
        from data import MATCHES

        sample = schedule_df()
        self.assertEqual(list(sample.columns), list(COLUMNS))
        self.assertEqual(len(sample), len(MATCHES))
        # ...but real rows are rendered as-is when provided.
        real = backend_bridge.schedule_display_rows(
            self._session("Greedy")["backend_context"], [dict(_REAL_ROW)])
        rendered = schedule_df(real)
        self.assertEqual(len(rendered), 1)
        self.assertEqual(rendered["Match"].iloc[0], "M001")


if __name__ == "__main__":
    unittest.main(verbosity=2)
