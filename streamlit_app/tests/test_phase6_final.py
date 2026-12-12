"""PHASE 6 verification: real Final schedule integration.

Run from ``streamlit_app``::

    python -m unittest tests.test_phase6_final -v

The Final page must show the schedule stored by Phase 4A/4B for the algorithm
selected via ``compare_selected`` (falling back to the first successful one),
never sample data and never by re-running an algorithm. The selection helpers are
pure and are checked directly; the retrieval path (``current_results`` →
``current_schedule_rows`` → ``schedule_df``) and the stale-dataset guard are
exercised by driving ``backend_bridge`` with plain dictionaries as the session,
so no Streamlit app starts and on-disk datasets are untouched.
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
from components.schedule import COLUMNS, schedule_df  # noqa: E402
from views.final import _evaluable, _resolve_selected, _selected_order  # noqa: E402

FINAL_PAGE = APP_DIR / "views" / "final.py"
UNAVAILABLE = backend_bridge.UNAVAILABLE

GREEDY = "GreedyBaseline"
GA = "GeneticAlgorithm"
MA = "MemeticAlgorithm"

_TINY = {"s_pop": 8, "s_gen": 5, "s_mut": 15, "s_local": 5}

# A backend schedule row referencing identifiers that exist in the created
# dataset below (teams T01.., slot S1, venue V01).
_REAL_ROW = {"match_id": "M001", "round": 1, "team_a": "T01", "team_b": "T02",
             "date": "2025-06-14", "slot_id": "S1", "venue_id": "V01"}


def _wizard_state(**overrides):
    """A small, fully valid Create-wizard state (4 teams -> single round robin)."""
    state = {
        "t_format": "Round robin",
        "t_name": "Final Cup",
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


def _record(order, results, failures=None):
    """A minimal stored attempt record (only the keys Final reads)."""
    return {"order": list(order), "results": results, "failures": failures or {}}


def _fake_result(api, name, schedule=None):
    """A minimal successful ``AlgorithmExecutionResult``."""
    return api.AlgorithmExecutionResult(
        algorithm_name=name, succeeded=True,
        best_schedule=[dict(_REAL_ROW)] if schedule is None else schedule,
        fitness=1.0, feasible=True, hard_constraints={}, soft_penalty=0.0,
        soft_components={}, fitness_result={}, execution_time=0.01,
        optimization_history=[], algorithm_config={}, metrics={}, raw_result=None)


def _lookups(session):
    data = session["backend_context"].data
    return (dict(zip(data["teams"]["team_id"], data["teams"]["team_name"])),
            dict(zip(data["time_slots"]["slot_id"], data["time_slots"]["start_time"])),
            dict(zip(data["venues"]["venue_id"], data["venues"]["venue_name"])))


class Phase6FinalSelectionTests(unittest.TestCase):
    """Selection resolution — pure helpers, no backend run."""

    def test_01_accepts_valid_backend_name(self):  # Test 1
        order = [GREEDY, GA, MA]
        for name in order:
            self.assertEqual(_resolve_selected(name, order), name)

    def test_02_rejects_default_ma_label(self):  # Test 2
        # "MA" is the UI label default, never a backend algorithm name.
        order = [GREEDY, GA, MA]
        self.assertEqual(_resolve_selected("MA", order), GREEDY)
        self.assertNotIn("MA", order)

    def test_03_invalid_or_missing_falls_back_to_first(self):  # Test 3
        order = [GA, MA]
        for bad in (None, "", "BOTH", "Greedy", GREEDY):
            self.assertEqual(_resolve_selected(bad, order), GA)

    def test_04_selected_failed_falls_back(self):  # Test 6
        # GA failed, so it is absent from the successful order.
        record = _record([GREEDY, GA, MA], {GREEDY: {}, MA: {}}, {GA: "engine error"})
        order = _selected_order(record)
        self.assertEqual(order, [GREEDY, MA])
        self.assertEqual(_resolve_selected(GA, order), GREEDY)

    def test_05_no_successful_results(self):  # Test 7
        record = _record([GREEDY, GA, MA], {},
                         {GREEDY: "a", GA: "b", MA: "c"})
        self.assertEqual(_selected_order(record), [])
        # Results without an explicit order still resolve to the stored keys.
        self.assertEqual(_selected_order(_record([], {MA: {}})), [MA])


class Phase6FinalRetrievalTests(unittest.TestCase):
    """Retrieval path and edge cases — real backend via plain dict sessions."""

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
        session.update({"algorithm": algorithm, "run_counter": 0, "gen_requested": False,
                        "results": None, "last_run": None, "selected_schedule": None, **_TINY})
        return session

    # --- 4 / 5: single-algorithm and BOTH attempts ---------------------------

    def test_06_single_algorithm_attempts(self):  # Test 4
        for code, name in {"Greedy": GREEDY, "GA": GA, "MA": MA}.items():
            with self.subTest(selection=code):
                session = self._session(code)
                with mock.patch.object(backend_bridge, "run_greedy",
                                       return_value=_fake_result(self.api, GREEDY)), \
                        mock.patch.object(backend_bridge, "run_genetic",
                                          return_value=_fake_result(self.api, GA)), \
                        mock.patch.object(backend_bridge, "run_memetic",
                                          return_value=_fake_result(self.api, MA)):
                    record = backend_bridge.execute_selection(session)

                order = _selected_order(record)
                self.assertEqual(order, [name])
                # The default "MA" label still resolves to the only success.
                selected = _resolve_selected("MA", order)
                self.assertEqual(selected, name)
                rows = backend_bridge.current_schedule_rows(session, selected)
                self.assertEqual(len(rows), 1)
                teams, _, _ = _lookups(session)
                self.assertEqual(rows[0]["Team A"], teams["T01"])

    def test_07_both_each_algorithm_selectable(self):  # Test 5
        session = self._session("BOTH")
        with mock.patch.object(backend_bridge, "run_greedy",
                               return_value=_fake_result(self.api, GREEDY)), \
                mock.patch.object(backend_bridge, "run_genetic",
                                  return_value=_fake_result(self.api, GA)), \
                mock.patch.object(backend_bridge, "run_memetic",
                                  return_value=_fake_result(self.api, MA)):
            record = backend_bridge.execute_selection(session)

        order = _selected_order(record)
        self.assertEqual(order, [GREEDY, GA, MA])
        for name in order:
            self.assertEqual(_resolve_selected(name, order), name)
            self.assertEqual(len(backend_bridge.current_schedule_rows(session, name)), 1)

    # --- 9: empty schedule ---------------------------------------------------

    def test_08_empty_schedule_is_empty_not_error(self):  # Test 9
        session = self._session("Greedy")
        with mock.patch.object(backend_bridge, "run_greedy",
                               return_value=_fake_result(self.api, GREEDY, schedule=[])):
            record = backend_bridge.execute_selection(session)

        self.assertEqual(record["status"], "succeeded")
        rows = backend_bridge.current_schedule_rows(session, GREEDY)
        self.assertEqual(rows, [])
        df = schedule_df(rows)
        self.assertTrue(df.empty)
        self.assertEqual(list(df.columns), list(COLUMNS))
        # The page guards on a non-empty row list, so no maths runs on an empty frame.
        self.assertFalse(bool(rows))

    # --- 10: stale dataset / no current results ------------------------------

    def test_09_stale_dataset_hides_results(self):  # Test 10
        session = self._session("Greedy")
        backend_bridge.execute_selection(session)
        self.assertIsNotNone(backend_bridge.current_results(session))

        switched, error = backend_bridge.activate_created_dataset(
            session, _wizard_state(teams=["A", "B", "C"]))
        self.assertTrue(switched, error)
        self.assertIsNone(backend_bridge.current_results(session))

    # --- 9: unresolved identifiers are safe ----------------------------------

    def test_10_unavailable_values_do_not_crash(self):  # Test 11
        session = self._session("Greedy")
        unknown = [{"match_id": "MX", "team_a": "T99", "team_b": None,
                    "date": "2025-06-14", "slot_id": "S99", "venue_id": "V99"}]
        rows = backend_bridge.schedule_display_rows(session["backend_context"], unknown)

        self.assertEqual(rows[0]["Team A"], UNAVAILABLE)
        self.assertEqual(rows[0]["Time"], UNAVAILABLE)
        self.assertEqual(rows[0]["Venue"], UNAVAILABLE)
        self.assertEqual(rows[0]["Court"], UNAVAILABLE)
        # An unresolved time means per-team maths must be skipped.
        self.assertFalse(_evaluable(rows))
        # Building the frame and the CSV must not raise.
        df = schedule_df(rows)
        self.assertEqual(len(df), 1)
        self.assertIn(UNAVAILABLE, df.to_csv(index=False))

    # --- 11: export uses the real rows ---------------------------------------

    def test_11_csv_export_uses_real_rows(self):  # Test 12
        session = self._session("Greedy")
        context = session["backend_context"]
        teams, slots, venues = _lookups(session)
        rows = backend_bridge.schedule_display_rows(context, [dict(_REAL_ROW)])
        csv = schedule_df(rows).to_csv(index=False)

        self.assertIn(teams["T01"], csv)
        self.assertIn(teams["T02"], csv)
        self.assertIn(slots["S1"], csv)
        self.assertIn(venues["V01"], csv)
        self.assertIn("M001", csv)

    # --- 12: no sample constants, no execution -------------------------------

    def test_12_final_page_uses_no_sample_data_or_execution(self):  # Test 13
        source = FINAL_PAGE.read_text(encoding="utf-8")
        for forbidden in ("MATCHES", "demo_notice", "execute_selection", "run_greedy", "run_genetic",
                          "run_memetic", "request_generation", "consume_generation_request"):
            self.assertNotIn(forbidden, source, f"Final must never reach '{forbidden}'")
        # It reads the stored attempt through the read-only accessors only.
        self.assertIn("current_results", source)
        self.assertIn("current_schedule_rows", source)
        self.assertIn("schedule_df", source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
