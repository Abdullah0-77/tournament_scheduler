"""PHASE 9 verification: Greedy runtime pre-validation.

Run from ``streamlit_app``::

    python -m unittest tests.test_phase9_greedy_prevalidation -v

The Greedy baseline cannot schedule an odd team count (its internal round
numbering disagrees with the dataset) and needs ``2 * rounds - 1`` calendar
days. ``backend_bridge.greedy_dataset_blocker`` reports these before running,
and ``execute_selection`` applies it to Greedy only, so GA/MA are never blocked
and no algorithm is silently substituted. The tests drive the real backend
through ``backend_bridge`` with plain dictionaries as the session, and stub the
runner where only the routing/validation matters.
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

_TINY = {"s_pop": 8, "s_gen": 5, "s_mut": 15, "s_local": 5}
GREEDY = "GreedyBaseline"
GA = "GeneticAlgorithm"
MA = "MemeticAlgorithm"


def _wizard_state(**overrides):
    """A small, fully valid Create-wizard state (defaults to 4 teams)."""
    state = {
        "t_format": "Round robin",
        "t_name": "Prevalidation Cup",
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


def _fake_result(api, name):
    """A minimal successful ``AlgorithmExecutionResult`` for routing tests."""
    return api.AlgorithmExecutionResult(
        algorithm_name=name, succeeded=True, best_schedule=[{"match_id": "M001"}],
        fitness=1.0, feasible=True, hard_constraints={}, soft_penalty=0.0,
        soft_components={}, fitness_result={}, execution_time=0.01,
        optimization_history=[], algorithm_config={}, metrics={}, raw_result=None)


# 4 teams -> 3 rounds -> the Greedy baseline needs 2*3-1 = 5 calendar days.
EVEN_ADEQUATE = _wizard_state()                        # 14-18 Jun -> 5 days (exactly enough)
EVEN_SHORT = _wizard_state(d_end=date(2025, 6, 16))    # 14-16 Jun -> 3 days (too short)
ODD = _wizard_state(teams=["Alpha", "Beta", "Gamma", "Delta", "Epsilon"],
                    d_end=date(2025, 6, 24))           # 5 teams -> long window, only the count is odd


class GreedyPrevalidationTests(unittest.TestCase):
    def setUp(self):
        self.api = backend_bridge.get_backend_api()
        self.session: dict = {}

    def tearDown(self):
        backend_bridge.cleanup_upload_root(self.session.get("active_upload_root"))

    def _activate(self, state, algorithm: str = "Greedy") -> dict:
        """Activate *state* as the real dataset and set the selection code."""
        session = self.session
        session.clear()
        activated, error = backend_bridge.activate_created_dataset(session, state)
        self.assertTrue(activated, error)
        session["algorithm"] = algorithm
        session["run_counter"] = 0
        session["gen_requested"] = False
        session["results"] = None
        session["last_run"] = None
        session["selected_schedule"] = None
        session.update(_TINY)
        return session

    # --- 1: odd team count blocks Greedy -------------------------------------

    def test_01_odd_team_dataset_blocks_greedy(self):
        session = self._activate(ODD, "Greedy")
        reason = backend_bridge.greedy_dataset_blocker(session["backend_context"])
        self.assertIsNotNone(reason)
        self.assertIn("odd number of teams (5)", reason)

        with mock.patch.object(backend_bridge, "run_greedy") as g:
            record = backend_bridge.execute_selection(session)

        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["results"], {})
        self.assertIn(GREEDY, record["failures"])
        self.assertTrue(record["failures"][GREEDY])
        self.assertFalse(g.called)

    # --- 2: even team count with enough days allows Greedy -------------------

    def test_02_even_team_adequate_span_allows_greedy(self):
        session = self._activate(EVEN_ADEQUATE, "Greedy")
        self.assertIsNone(backend_bridge.greedy_dataset_blocker(session["backend_context"]))

        with mock.patch.object(backend_bridge, "run_greedy",
                               return_value=_fake_result(self.api, GREEDY)) as g:
            record = backend_bridge.execute_selection(session)

        self.assertTrue(g.called)
        self.assertEqual(record["status"], "succeeded", record.get("failures"))
        self.assertEqual(record["order"], [GREEDY])
        self.assertIn(GREEDY, record["results"])
        self.assertEqual(record["failures"], {})

    # --- 3: even team count with too few days blocks Greedy ------------------

    def test_03_even_team_short_span_blocks_greedy(self):
        session = self._activate(EVEN_SHORT, "Greedy")
        reason = backend_bridge.greedy_dataset_blocker(session["backend_context"])
        self.assertIsNotNone(reason)
        self.assertIn("3 rounds", reason)
        self.assertIn("at least 5 calendar days", reason)
        self.assertIn("window has 3", reason)

        with mock.patch.object(backend_bridge, "run_greedy") as g:
            record = backend_bridge.execute_selection(session)

        self.assertEqual(record["status"], "failed")
        self.assertFalse(g.called)
        self.assertIn(GREEDY, record["failures"])

    # --- 4 / 5: GA and MA are never blocked (odd teams included) -------------

    def test_04_ga_runs_on_odd_team_dataset(self):
        session = self._activate(ODD, "GA")
        # Greedy is blocked here, but the selection is GA only.
        self.assertIsNotNone(backend_bridge.greedy_dataset_blocker(session["backend_context"]))
        with mock.patch.object(backend_bridge, "run_genetic",
                               return_value=_fake_result(self.api, GA)) as ga:
            record = backend_bridge.execute_selection(session)

        self.assertTrue(ga.called)
        self.assertEqual(record["status"], "succeeded", record.get("failures"))
        self.assertEqual(record["order"], [GA])
        self.assertEqual(record["failures"], {})

    def test_05_ma_runs_on_odd_team_dataset(self):
        session = self._activate(ODD, "MA")
        with mock.patch.object(backend_bridge, "run_memetic",
                               return_value=_fake_result(self.api, MA)) as ma:
            record = backend_bridge.execute_selection(session)

        self.assertTrue(ma.called)
        self.assertEqual(record["status"], "succeeded", record.get("failures"))
        self.assertEqual(record["order"], [MA])
        self.assertEqual(record["failures"], {})

    # --- 6: BOTH blocks Greedy but still runs GA and MA ----------------------

    def test_06_both_blocks_greedy_and_runs_ga_ma(self):
        session = self._activate(ODD, "BOTH")
        with mock.patch.object(backend_bridge, "run_greedy") as g, \
                mock.patch.object(backend_bridge, "run_genetic",
                                  return_value=_fake_result(self.api, GA)) as ga, \
                mock.patch.object(backend_bridge, "run_memetic",
                                  return_value=_fake_result(self.api, MA)) as ma:
            record = backend_bridge.execute_selection(session)

        self.assertFalse(g.called, "blocked Greedy must not run")
        self.assertTrue(ga.called)
        self.assertTrue(ma.called)
        self.assertEqual(record["status"], "partial")
        self.assertEqual(record["order"], [GREEDY, GA, MA])
        self.assertEqual(sorted(record["results"]), [GA, MA])
        self.assertEqual(list(record["failures"]), [GREEDY])

    # --- 7: the blocked Greedy runner is never called ------------------------

    def test_07_blocked_greedy_runner_is_never_called(self):
        cases = {"odd teams": ODD, "short span": EVEN_SHORT}
        for label, state in cases.items():
            with self.subTest(case=label):
                session = self._activate(state, "Greedy")
                with mock.patch.object(backend_bridge, "run_greedy") as g:
                    backend_bridge.execute_selection(session)
                self.assertFalse(g.called)

    # --- 8: existing Greedy behaviour is preserved on adequate even datasets --

    def test_08_adequate_even_dataset_preserves_greedy_behavior(self):
        session = self._activate(EVEN_ADEQUATE, "Greedy")
        self.assertIsNone(backend_bridge.greedy_dataset_blocker(session["backend_context"]))
        # No mocking: the real Greedy baseline must still run and succeed.
        record = backend_bridge.execute_selection(session)
        self.assertEqual(record["status"], "succeeded", record.get("failures"))
        result = record["results"][GREEDY]
        self.assertTrue(result["succeeded"])
        self.assertGreater(len(result["best_schedule"]), 0)

    # --- 9: reasons are clear and actionable ---------------------------------

    def test_09_blocker_reasons_are_clear_and_actionable(self):
        odd = backend_bridge.greedy_dataset_blocker(
            self._activate(ODD, "Greedy")["backend_context"])
        self.assertIn("Genetic Algorithm", odd)
        self.assertIn("Memetic Algorithm", odd)

        short = backend_bridge.greedy_dataset_blocker(
            self._activate(EVEN_SHORT, "Greedy")["backend_context"])
        self.assertIn("Genetic Algorithm", short)
        self.assertIn("Memetic Algorithm", short)
        self.assertIn("Dates step", short)

    # --- 10: failed attempt preserves the previous result and the counter ----

    def test_10_blocked_greedy_run_preserves_previous_success(self):
        session = self._activate(ODD, "GA")
        with mock.patch.object(backend_bridge, "run_genetic",
                               return_value=_fake_result(self.api, GA)):
            first = backend_bridge.execute_selection(session)
        self.assertEqual(first["status"], "succeeded")

        session["algorithm"] = "Greedy"
        blocked = backend_bridge.execute_selection(session)
        self.assertEqual(blocked["status"], "failed")
        self.assertEqual(blocked["run_number"], 2)
        # A run that produced no schedule must not overwrite the last success.
        self.assertEqual(session["results"]["run_id"], first["run_id"])
        self.assertEqual(sorted(session["results"]["results"]), [GA])

    # --- 11: the helper is safe without usable context data ------------------

    def test_11_blocker_handles_missing_context_safely(self):
        self.assertIsNone(backend_bridge.greedy_dataset_blocker(None))
        self.assertIsNone(backend_bridge.greedy_dataset_blocker(object()))


if __name__ == "__main__":
    unittest.main()
