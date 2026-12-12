"""PHASE 4A verification: algorithm selection, settings and real execution.

Run from ``streamlit_app``::

    python -m unittest tests.test_phase4a_execution -v

The tests drive the real backend through ``backend_bridge`` using plain
dictionaries as session objects, so no Streamlit app starts and the project
datasets on disk are never modified. Lightweight smoke executions (Greedy, GA,
MA) run for real on a small created dataset; the remaining scenarios use a
stubbed runner where only the call routing matters.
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

# Tiny but valid search settings, so a real GA/MA run stays quick.
_TINY = {"s_pop": 8, "s_gen": 5, "s_mut": 15, "s_local": 5}


def _wizard_state(**overrides):
    """A small, fully valid Create-wizard state (4 teams -> single round robin)."""
    state = {
        "t_format": "Round robin",
        "t_name": "Execution Cup",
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


def _fake_result(api, name: str):
    """A minimal successful ``AlgorithmExecutionResult`` for routing tests."""
    return api.AlgorithmExecutionResult(
        algorithm_name=name, succeeded=True, best_schedule=[{"match_id": "M001"}],
        fitness=1.0, feasible=True, hard_constraints={}, soft_penalty=0.0,
        soft_components={}, fitness_result={}, execution_time=0.01,
        optimization_history=[], algorithm_config={}, metrics={}, raw_result=None)


class Phase4AExecutionTests(unittest.TestCase):
    def setUp(self):
        self.api = backend_bridge.get_backend_api()
        self.session: dict = {}

    def tearDown(self):
        backend_bridge.cleanup_upload_root(self.session.get("active_upload_root"))

    def _session(self, algorithm: str, **controls) -> dict:
        """A session with a real, active created dataset and the tiny controls."""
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
        session.update(controls)
        return session

    # --- 1 / 2 / 3: real smoke executions ------------------------------------

    def test_01_greedy_execution(self):  # Test 1
        session = self._session("Greedy")
        # Greedy stands for exactly one backend algorithm and carries no config.
        names, configs = backend_bridge.selection_configs(session, "Greedy")
        self.assertEqual(names, ["GreedyBaseline"])
        self.assertEqual(configs, {"GreedyBaseline": None})

        record = backend_bridge.execute_selection(session)
        self.assertEqual(record["status"], "succeeded", record.get("failures"))
        self.assertEqual(record["run_number"], 1)
        self.assertEqual(record["order"], ["GreedyBaseline"])
        result = record["results"]["GreedyBaseline"]
        self.assertTrue(result["succeeded"])
        self.assertGreater(len(result["best_schedule"]), 0)
        self.assertIsInstance(result["feasible"], bool)

    def test_02_ga_execution(self):  # Test 2
        session = self._session("GA")
        record = backend_bridge.execute_selection(session)
        self.assertEqual(record["status"], "succeeded", record.get("failures"))
        self.assertEqual(record["order"], ["GeneticAlgorithm"])
        result = record["results"]["GeneticAlgorithm"]
        self.assertGreater(len(result["best_schedule"]), 0)
        self.assertEqual(result["algorithm_name"], "GeneticAlgorithm")

    def test_03_ma_execution(self):  # Test 3
        session = self._session("MA")
        record = backend_bridge.execute_selection(session)
        self.assertEqual(record["status"], "succeeded", record.get("failures"))
        self.assertEqual(record["order"], ["MemeticAlgorithm"])
        result = record["results"]["MemeticAlgorithm"]
        self.assertGreater(len(result["best_schedule"]), 0)
        self.assertEqual(result["algorithm_name"], "MemeticAlgorithm")

    # --- 4: routing -----------------------------------------------------------

    def test_04_only_selected_algorithm_is_called(self):  # Test 4
        # Exact backend calls for every selection code (BOTH included).
        cases = {
            "Greedy": (["GreedyBaseline"], {"run_greedy": True, "run_genetic": False, "run_memetic": False}),
            "GA": (["GeneticAlgorithm"], {"run_greedy": False, "run_genetic": True, "run_memetic": False}),
            "MA": (["MemeticAlgorithm"], {"run_greedy": False, "run_genetic": False, "run_memetic": True}),
            "BOTH": (["GreedyBaseline", "GeneticAlgorithm", "MemeticAlgorithm"],
                     {"run_greedy": True, "run_genetic": True, "run_memetic": True}),
        }
        for code, (order, expected_calls) in cases.items():
            with self.subTest(selection=code):
                session = self._session(code)
                with mock.patch.object(backend_bridge, "run_greedy",
                                       return_value=_fake_result(self.api, "GreedyBaseline")) as g, \
                        mock.patch.object(backend_bridge, "run_genetic",
                                          return_value=_fake_result(self.api, "GeneticAlgorithm")) as ga, \
                        mock.patch.object(backend_bridge, "run_memetic",
                                          return_value=_fake_result(self.api, "MemeticAlgorithm")) as ma:
                    record = backend_bridge.execute_selection(session)

                runners = {"run_greedy": g, "run_genetic": ga, "run_memetic": ma}
                self.assertEqual(record["status"], "succeeded")
                self.assertEqual(record["order"], order)
                self.assertEqual(sorted(record["results"]), sorted(order))
                for runner_name, fn in runners.items():
                    if expected_calls[runner_name]:
                        self.assertTrue(fn.called, f"{runner_name} should have been called")
                    else:
                        self.assertFalse(fn.called, f"{runner_name} must not have been called")
                # Greedy receives only the context — never a GA/MA configuration.
                if expected_calls["run_greedy"]:
                    self.assertEqual(len(g.call_args.args), 1)
                    self.assertEqual(g.call_args.kwargs, {})
                # GA/MA always receive a validated configuration object.
                if expected_calls["run_genetic"]:
                    self.assertIsNotNone(ga.call_args.args[1])
                if expected_calls["run_memetic"]:
                    self.assertIsNotNone(ma.call_args.args[1])

    def test_04b_selection_ui_exposes_each_algorithm_independently(self):  # Test 4 (UI)
        from data import ALGORITHMS

        rows = {row[0]: row for row in ALGORITHMS}
        self.assertEqual(len(rows), len(ALGORITHMS), "selection codes must be unique")
        # The UI offers exactly the supported selections — no more, no less.
        self.assertEqual(set(rows), set(backend_bridge.ALGORITHM_CHOICES))
        # Greedy, GA and MA are each an independent, single-algorithm selection.
        for code, expected in (("Greedy", ["GreedyBaseline"]), ("GA", ["GeneticAlgorithm"]),
                               ("MA", ["MemeticAlgorithm"])):
            self.assertIn(code, rows)
            self.assertEqual(backend_bridge.algorithms_for_selection(code), expected)
        # BOTH is the only multi-algorithm selection, and the UI states which ones.
        self.assertEqual(backend_bridge.algorithms_for_selection("BOTH"),
                         ["GreedyBaseline", "GeneticAlgorithm", "MemeticAlgorithm"])
        both_text = " ".join(str(row) for row in rows["BOTH"][1:])
        for word in ("Greedy", "GA", "MA"):
            self.assertIn(word, both_text)

    # --- 5 / 6: configuration reaches the backend -----------------------------

    def test_05_ga_configuration_reaches_backend(self):  # Test 5
        session = self._session(
            "GA", s_pop=7, s_gen=9, s_mut=20,
            pref_max=3, pref_max_on=True,
        )
        with mock.patch.object(backend_bridge, "run_genetic",
                               return_value=_fake_result(self.api, "GeneticAlgorithm")) as ga:
            record = backend_bridge.execute_selection(session)

        self.assertTrue(ga.called)
        config = ga.call_args.args[1]
        self.assertEqual(config.population_size, 7)
        self.assertEqual(config.max_generations, 9)
        self.assertAlmostEqual(config.mutation_prob, 0.20, places=9)
        self.assertEqual(config.max_matches_per_team_per_day, 3)
        # The effective configuration is exactly the one recorded for the run.
        recorded = record["configs"]["GeneticAlgorithm"]
        self.assertEqual(recorded["population_size"], 7)
        self.assertEqual(recorded["max_generations"], 9)
        self.assertAlmostEqual(recorded["mutation_prob"], 0.20, places=9)
        self.assertEqual(recorded["max_matches_per_team_per_day"], 3)

    def test_ga_daily_limit_is_omitted_when_disabled(self):  # Test 5 (configuration)
        session = self._session(
            "GA", s_pop=7, s_gen=9, s_mut=20,
            pref_max=3, pref_max_on=False,
        )
        with mock.patch.object(
                backend_bridge, "run_genetic",
                return_value=_fake_result(self.api, "GeneticAlgorithm")) as ga:
            backend_bridge.execute_selection(session)

        self.assertIsNone(ga.call_args.args[1].max_matches_per_team_per_day)

    def test_ga_daily_limit_rejects_non_integer_value(self):
        session = self._session("GA", pref_max=2.5, pref_max_on=True)

        errors = backend_bridge.validate_selection(session)

        self.assertTrue(any("max_matches_per_team_per_day" in error for error in errors))

    def test_06_ma_configuration_reaches_backend(self):  # Test 6
        session = self._session("MA", s_pop=6, s_gen=4, s_mut=10, s_local=50)
        default_budget = backend_bridge.default_ma_config()["ls_evals_per_generation"]
        with mock.patch.object(backend_bridge, "run_memetic",
                               return_value=_fake_result(self.api, "MemeticAlgorithm")) as ma:
            record = backend_bridge.execute_selection(session)

        self.assertTrue(ma.called)
        config = ma.call_args.args[1]
        self.assertEqual(config.population_size, 6)
        self.assertEqual(config.max_generations, 4)
        self.assertAlmostEqual(config.mutation_prob, 0.10, places=9)
        self.assertEqual(config.ls_evals_per_generation, int(round(default_budget * 0.5)))
        self.assertEqual(record["configs"]["MemeticAlgorithm"]["ls_evals_per_generation"],
                         int(round(default_budget * 0.5)))

    # --- 7: invalid configuration --------------------------------------------

    def test_07_invalid_configuration_prevents_execution(self):  # Test 7
        session = self._session("GA", s_pop=0)  # population_size must be >= 1
        errors = backend_bridge.validate_selection(session)
        self.assertTrue(errors)
        with mock.patch.object(backend_bridge, "run_genetic") as ga:
            record = backend_bridge.execute_selection(session)
        self.assertEqual(record["status"], "invalid_config")
        self.assertFalse(ga.called, "no algorithm may run with an invalid configuration")
        self.assertEqual(session["run_counter"], 0)
        self.assertFalse(session["results"])

    # --- 8: missing active dataset -------------------------------------------

    def test_08_missing_active_dataset_prevents_execution(self):  # Test 8
        session = {"algorithm": "Greedy", "dataset_key": "default", "run_counter": 0}
        with mock.patch.object(backend_bridge, "run_greedy") as g:
            record = backend_bridge.execute_selection(session)
        self.assertEqual(record["status"], "no_dataset")
        self.assertFalse(g.called)
        self.assertEqual(session["run_counter"], 0)
        self.assertIsNone(session.get("results"))

    def test_08b_unsupported_selection_prevents_execution(self):  # Test 8 (variant)
        session = self._session("Simulated Annealing")
        errors = backend_bridge.validate_selection(session)
        self.assertEqual(len(errors), 1)
        self.assertIn("not a supported algorithm selection", errors[0])
        record = backend_bridge.execute_selection(session)
        self.assertEqual(record["status"], "unsupported_algorithm")
        self.assertEqual(session["run_counter"], 0)

    # --- 9: real returned data and metrics -----------------------------------

    def test_09_successful_execution_stores_returned_data_and_metrics(self):  # Test 9
        session = self._session("GA")
        record = backend_bridge.execute_selection(session)

        stored = session["results"]
        self.assertIsNot(stored, None)
        self.assertEqual(stored["dataset_key"], session["dataset_key"])
        self.assertEqual(backend_bridge.current_results(session), stored)

        result = stored["results"]["GeneticAlgorithm"]
        self.assertGreater(len(result["best_schedule"]), 0)
        self.assertIsInstance(result["feasible"], bool)
        self.assertIn("metrics", result)
        self.assertIn("generations_run", result["metrics"])
        self.assertGreater(result["execution_time"], 0.0)
        self.assertIsInstance(stored["duration"], float)
        # A unique run id was assigned for this attempt.
        self.assertTrue(stored["run_id"])
        self.assertNotEqual(stored["run_id"], "")

    # --- 10: failed run preserves the previous successful result -------------

    def test_10_failed_run_preserves_previous_success(self):  # Test 10
        session = self._session("Greedy")
        ok = backend_bridge.execute_selection(session)
        self.assertEqual(ok["status"], "succeeded")
        previous = session["results"]
        self.assertIsNotNone(previous)

        with mock.patch.object(backend_bridge, "run_greedy", side_effect=RuntimeError("engine exploded")):
            failed = backend_bridge.execute_selection(session)
        self.assertEqual(failed["status"], "failed")
        # The previous successful result is untouched...
        self.assertIs(session["results"], previous)
        # ...and the failed attempt is still recorded (with its own run id).
        self.assertEqual(session["last_run"]["status"], "failed")
        self.assertIsNot(session["last_run"]["run_id"], previous["run_id"])
        self.assertEqual(failed["run_number"], ok["run_number"] + 1)

    # --- 11: dataset switching invalidates the old result --------------------

    def test_11_dataset_switch_invalidates_old_result(self):  # Test 11
        session = self._session("Greedy")
        backend_bridge.execute_selection(session)
        self.assertIsNotNone(backend_bridge.current_results(session))
        old_key = session["dataset_key"]

        switched, error = backend_bridge.activate_created_dataset(
            session, _wizard_state(teams=["A", "B", "C"]))
        self.assertTrue(switched, error)
        self.assertNotEqual(session["dataset_key"], old_key)
        # The previous run can no longer be treated as the current result.
        self.assertIsNone(backend_bridge.current_results(session))

    # --- 12: reruns never execute again --------------------------------------

    def test_12_reruns_do_not_execute_again(self):  # Test 12
        session = self._session("Greedy")

        # Merely rendering the page (no explicit request) never runs anything.
        self.assertFalse(backend_bridge.consume_generation_request(session))
        self.assertEqual(session["run_counter"], 0)
        self.assertIsNone(session["results"])

        # An explicit request executes exactly once...
        backend_bridge.request_generation(session)
        self.assertTrue(backend_bridge.consume_generation_request(session))
        backend_bridge.execute_selection(session)
        self.assertEqual(session["run_counter"], 1)

        # ...and any further rerun consumes nothing, so nothing executes again.
        with mock.patch.object(backend_bridge, "run_greedy") as g:
            for _ in range(3):
                self.assertFalse(backend_bridge.consume_generation_request(session))
        self.assertFalse(g.called)
        self.assertEqual(session["run_counter"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
