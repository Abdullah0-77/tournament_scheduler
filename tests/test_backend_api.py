"""Comprehensive unit and integration tests for backend_api.py and data_loader.py."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import backend_api  # noqa: E402
from data_loader import load_dataset, validate_dataset as raw_validate_dataset  # noqa: E402
from dataset_generator import generate_instance  # noqa: E402
from genetic_algorithm import GAConfig, GAResult, Individual, evaluate, run_ga  # noqa: E402
from greedy_baseline import generate_greedy_schedule  # noqa: E402
from memetic_algorithm import MAConfig, run_ma  # noqa: E402
from problem_model import build_problem, create_match_dictionary  # noqa: E402
from scheduling import InstanceDataError, fitness as official_fitness, load_instance, validate  # noqa: E402


class TestBackendAPI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="tournapro_test_")
        self.tmp_path = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _create_small_dataset(self, name: str = "ext_4", num_teams: int = 4) -> Path:
        folder = self.tmp_path / name
        generate_instance(
            str(folder),
            num_teams=num_teams,
            num_venues=2 if num_teams == 4 else 4,
            num_slots=2 if num_teams == 4 else 4,
            num_days=10 if num_teams == 4 else 15,
            start_date="2027-01-01",
        )
        return folder.resolve()

    # 1. Import safety
    def test_import_has_no_side_effects(self) -> None:
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(BACKEND_DIR)!r}); "
            "import backend_api; "
            "assert 'streamlit' not in sys.modules"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(self.tmp_path),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), "")
        self.assertEqual(proc.stderr.strip(), "")

    # 2. Load default dataset (and independent of cwd)
    def test_load_default_dataset_and_metadata(self) -> None:
        data = backend_api.load_default_dataset()
        self.assertEqual(len(data["teams"]), 18)
        self.assertEqual(len(data["matches"]), 153)
        self.assertEqual(len(data["venues"]), 6)
        self.assertEqual(len(data["time_slots"]), 4)
        self.assertIsNotNone(data["feasible_schedule"])

        meta = backend_api.inspect_dataset(backend_api.DEFAULT_DATASET_PATH)
        self.assertEqual(meta["num_teams"], 18)
        self.assertEqual(meta["num_matches"], 153)
        self.assertEqual(meta["num_venues"], 6)
        self.assertEqual(meta["num_slots"], 4)
        self.assertEqual(meta["num_dates"], 33)
        self.assertTrue(meta["has_reference_schedule"])

    def test_load_default_dataset_from_different_cwd(self) -> None:
        old_cwd = Path.cwd()
        try:
            os.chdir(self.tmp_path)
            data = load_dataset("dataset")
            self.assertEqual(len(data["teams"]), 18)
        finally:
            os.chdir(old_cwd)

    # 3. Load external dataset using an absolute path
    def test_load_external_dataset_absolute_path(self) -> None:
        ext_dir = self._create_small_dataset("abs_4", num_teams=4)
        self.assertTrue(ext_dir.is_absolute())
        data = backend_api.load_external_dataset(ext_dir)
        self.assertEqual(len(data["teams"]), 4)
        self.assertEqual(len(data["matches"]), 6)

    # 4. Validate valid folder & dictionary inputs consistently
    def test_validate_valid_folder_and_dict_match(self) -> None:
        ext_dir = self._create_small_dataset("valid_4", num_teams=4)
        data = backend_api.load_external_dataset(ext_dir)

        folder_res = backend_api.validate_dataset(ext_dir)
        dict_res = backend_api.validate_dataset(data)

        self.assertTrue(folder_res["valid"])
        self.assertEqual(folder_res["source_type"], "folder")
        self.assertTrue(dict_res["valid"])
        self.assertEqual(dict_res["source_type"], "dict")

        for key in (
            "num_teams",
            "num_matches",
            "num_venues",
            "num_slots",
            "num_dates",
            "dates",
            "fixed_rounds",
            "round_dates_fixed",
            "preference_evaluation",
        ):
            self.assertEqual(folder_res["metadata"][key], dict_res["metadata"][key])

    # 5. Validate invalid datasets (folder & dictionary)
    def test_validate_invalid_datasets_folder_and_dict(self) -> None:
        ext_dir = self._create_small_dataset("invalid_base", num_teams=4)

        # (a) Missing column in teams.csv (both folder & dict)
        bad_col_dir = self.tmp_path / "bad_col"
        shutil.copytree(ext_dir, bad_col_dir)
        bad_data = backend_api.load_external_dataset(bad_col_dir)
        bad_data["teams"] = bad_data["teams"].drop(columns=["minimum_rest_hours"])
        bad_data["teams"].to_csv(bad_col_dir / "teams.csv", index=False)

        self.assertFalse(backend_api.validate_dataset(bad_col_dir)["valid"])
        self.assertFalse(backend_api.validate_dataset(bad_data)["valid"])
        with self.assertRaises(ValueError):
            raw_validate_dataset(bad_data)

        # (b) Self-play match (both folder & dict)
        self_play_dir = self.tmp_path / "self_play"
        shutil.copytree(ext_dir, self_play_dir)
        sp_data = backend_api.load_external_dataset(self_play_dir)
        sp_data["matches"].loc[0, "team_b"] = sp_data["matches"].loc[0, "team_a"]
        sp_data["matches"].to_csv(self_play_dir / "matches.csv", index=False)

        self.assertFalse(backend_api.validate_dataset(self_play_dir)["valid"])
        self.assertFalse(backend_api.validate_dataset(sp_data)["valid"])
        with self.assertRaises(ValueError):
            raw_validate_dataset(sp_data)

        # (c) Config mismatch caught identically on folder and dict via load_instance
        cfg_bad_dir = self.tmp_path / "cfg_bad"
        shutil.copytree(ext_dir, cfg_bad_dir)
        cfg_bad_data = backend_api.load_external_dataset(cfg_bad_dir)
        cfg_bad_data["config"] = dict(cfg_bad_data["config"], num_teams=99)
        (cfg_bad_dir / "config.json").write_text(
            json.dumps(cfg_bad_data["config"]), encoding="utf-8"
        )

        res_folder = backend_api.validate_dataset(cfg_bad_dir)
        res_dict = backend_api.validate_dataset(cfg_bad_data)
        self.assertFalse(res_folder["valid"])
        self.assertFalse(res_dict["valid"])
        self.assertEqual(res_folder["error_type"], "InstanceDataError")
        self.assertEqual(res_dict["error_type"], "InstanceDataError")
        with self.assertRaises(InstanceDataError):
            backend_api.validate_dataset(cfg_bad_data, raise_on_error=True)

        # (d) Missing required file
        missing_file_dir = self.tmp_path / "missing_file"
        shutil.copytree(ext_dir, missing_file_dir)
        (missing_file_dir / "venues.csv").unlink()
        with self.assertRaises(FileNotFoundError):
            backend_api.load_external_dataset(missing_file_dir)

    # 6. Missing dataset path
    def test_missing_dataset_paths(self) -> None:
        missing = self.tmp_path / "does_not_exist"
        with self.assertRaises(FileNotFoundError):
            backend_api.load_external_dataset(missing)
        with self.assertRaises(FileNotFoundError):
            backend_api.prepare_scheduling_context(missing)
        res = backend_api.validate_dataset(missing)
        self.assertFalse(res["valid"])
        self.assertEqual(res["error_type"], "FileNotFoundError")

    # 7. Problem construction
    def test_build_scheduling_problem(self) -> None:
        ext_dir = self._create_small_dataset("prob_4", num_teams=4)
        problem = backend_api.build_scheduling_problem(ext_dir)
        instance = backend_api.load_scheduling_instance(ext_dir)
        self.assertEqual(len(problem["teams"]), len(instance.teams))
        self.assertEqual(len(problem["matches"]), len(instance.matches))

        ctx = backend_api.prepare_scheduling_context(ext_dir)
        self.assertEqual(ctx.metadata["num_teams"], 4)

    # 8. Greedy execution & equivalence
    def test_run_greedy_and_equivalence(self) -> None:
        res = backend_api.run_greedy(backend_api.DEFAULT_DATASET_PATH)
        self.assertEqual(res.algorithm_name, "GreedyBaseline")
        self.assertTrue(res.succeeded)
        self.assertTrue(res.feasible)
        self.assertEqual(res.hard_constraints["H_total"], 0)
        self.assertIsNotNone(res.best_schedule)

        direct_prob = build_problem(load_dataset(backend_api.DEFAULT_DATASET_PATH))
        direct_sched = generate_greedy_schedule(direct_prob)
        self.assertEqual(res.best_schedule, direct_sched)

    # 9. GA execution, valid overrides, result retrieval, equivalence
    def test_run_ga_and_equivalence(self) -> None:
        ext_dir = self._create_small_dataset("ga_4", num_teams=4)
        overrides = {
            "population_size": 10,
            "max_generations": 3,
            "random_seed": 7,
            "verbose": False,
        }
        api_res = backend_api.run_genetic_algorithm(ext_dir, **overrides)
        self.assertEqual(api_res.algorithm_name, "GeneticAlgorithm")
        self.assertTrue(api_res.succeeded)
        self.assertEqual(api_res.metrics["generations_run"], 3)
        self.assertEqual(len(api_res.optimization_history), 4)

        payload = json.dumps(api_res.to_dict())
        self.assertIn("GeneticAlgorithm", payload)

        # Regression equivalence against direct run_ga
        data = load_dataset(ext_dir)
        inst = load_instance(ext_dir)
        prob = build_problem(data)
        direct_res = run_ga(prob, inst, GAConfig(**overrides), dataset_folder=str(ext_dir))
        self.assertEqual(api_res.fitness, direct_res.best_individual.fitness_value)
        self.assertEqual(api_res.best_schedule, direct_res.best_schedule)

    def test_ga_result_feasibility_includes_enabled_daily_limit(self) -> None:
        ext_dir = self.tmp_path / "daily_limit_4"
        generate_instance(
            str(ext_dir), num_teams=4, num_venues=2, num_slots=2,
            num_days=10, start_date="2027-01-01", minimum_rest_hours=0,
        )
        data = load_dataset(str(ext_dir))
        instance = load_instance(str(ext_dir))
        problem = build_problem(data)
        by_round = {}
        for match in problem["matches"]:
            by_round.setdefault(int(match["round"]), []).append(match)

        schedule = []
        dates = problem["dates"]
        slots = problem["slots"]
        venues = problem["venues"]
        for round_id, matches in sorted(by_round.items()):
            day_index = 0 if round_id <= 2 else round_id - 2
            slot_index = round_id - 1 if round_id <= 2 else 0
            for index, match in enumerate(matches):
                schedule.append(create_match_dictionary(
                    match, round_id, dates[day_index],
                    slots[slot_index]["slot_id"],
                    venues[index % len(venues)]["venue_id"],
                ))

        individual = evaluate(schedule, instance, max_matches_per_team_per_day=1)
        self.assertTrue(validate(schedule, instance)["feasible"])
        self.assertFalse(individual.feasible)
        ga_result = GAResult(
            best_individual=individual,
            best_schedule=schedule,
            history=[],
            generations_run=0,
            config=GAConfig(max_matches_per_team_per_day=1),
        )
        with mock.patch.object(backend_api, "run_ga", return_value=ga_result):
            result = backend_api.run_genetic_algorithm(
                ext_dir,
                population_size=3,
                max_generations=0,
                max_matches_per_team_per_day=1,
                verbose=False,
            )

        self.assertEqual(result.hard_constraints["H_total"], 0)
        self.assertFalse(result.feasible)
        self.assertEqual(result.metrics["max_matches_per_team_per_day_limit"], 1)
        self.assertGreater(result.metrics["max_matches_per_team_per_day_violations"], 0)

    def test_ga_daily_limit_must_be_positive_integer(self) -> None:
        with self.assertRaises(backend_api.InvalidConfigurationError):
            backend_api.build_ga_config(max_matches_per_team_per_day=0)

    # 10. MA execution, valid overrides, result retrieval, equivalence
    def test_run_ma_and_equivalence(self) -> None:
        ext_dir = self._create_small_dataset("ma_4", num_teams=4)
        overrides = {
            "population_size": 10,
            "max_generations": 2,
            "ls_strategy": "best",
            "ls_max_evals": 20,
            "ls_evals_per_generation": 40,
            "random_seed": 7,
            "verbose": False,
        }
        api_res = backend_api.run_memetic_algorithm(ext_dir, **overrides)
        self.assertEqual(api_res.algorithm_name, "MemeticAlgorithm")
        self.assertTrue(api_res.succeeded)
        self.assertIn("ls_evaluations", api_res.metrics)
        self.assertIn("ls_history", api_res.metrics)
        self.assertIn("total_evaluations", api_res.metrics)

        payload = json.dumps(api_res.to_dict())
        self.assertIn("MemeticAlgorithm", payload)

        # Regression equivalence against direct run_ma
        data = load_dataset(ext_dir)
        inst = load_instance(ext_dir)
        prob = build_problem(data)
        direct_res = run_ma(prob, inst, MAConfig(**overrides), dataset_folder=str(ext_dir))
        self.assertEqual(api_res.fitness, direct_res.best_individual.fitness_value)
        self.assertEqual(api_res.best_schedule, direct_res.best_schedule)

    # 11. Configuration defaults & unknown parameter rejection
    def test_config_defaults_and_unknown_rejection(self) -> None:
        self.assertEqual(backend_api.get_default_ga_config(), vars(GAConfig()))
        self.assertEqual(backend_api.get_default_ma_config(), vars(MAConfig()))

        with self.assertRaises(backend_api.InvalidConfigurationError):
            backend_api.build_ga_config(pop_size=50)
        with self.assertRaises(backend_api.InvalidConfigurationError):
            backend_api.build_ga_config(ls_strategy="first")
        with self.assertRaises(backend_api.InvalidConfigurationError):
            backend_api.build_ma_config(unknown_param=123)
        with self.assertRaises(backend_api.InvalidConfigurationError):
            backend_api.build_ma_config(ls_strategy="invalid")
        with self.assertRaises(backend_api.InvalidConfigurationError):
            backend_api.run_genetic_algorithm(
                self._create_small_dataset("cfg_err"), bogus_key=1
            )

    # 12. Schedule evaluation endpoints match official functions
    def test_schedule_evaluation_functions(self) -> None:
        ctx = backend_api.prepare_scheduling_context(backend_api.DEFAULT_DATASET_PATH)
        greedy_res = backend_api.run_greedy(ctx)
        sched = greedy_res.best_schedule

        hard = backend_api.validate_schedule_feasibility(sched, ctx.instance)
        self.assertEqual(hard, validate(sched, ctx.instance))

        scored = backend_api.evaluate_schedule_fitness(sched, ctx.instance)
        self.assertEqual(scored, official_fitness(sched, ctx.instance))

        soft = backend_api.evaluate_soft_objectives(sched, ctx.instance)
        self.assertEqual(set(soft), {"S1", "S2", "S3"})

        legacy = backend_api.evaluate_legacy_feasibility(sched, ctx.problem)
        self.assertTrue(legacy["feasible"])

        combined = backend_api.evaluate_schedule(sched, ctx.instance)
        self.assertEqual(combined["fitness"], scored["fitness"])
        self.assertEqual(combined["hard_constraints"], hard)

    # 13. Executing algorithms from an already-loaded dictionary
    def test_execute_from_loaded_dict(self) -> None:
        ext_dir = self._create_small_dataset("dict_exec", num_teams=4)
        data = backend_api.load_external_dataset(ext_dir)
        res = backend_api.run_genetic_algorithm(
            copy.deepcopy(data),
            population_size=8,
            max_generations=2,
            random_seed=42,
            verbose=False,
        )
        self.assertTrue(res.succeeded)
        self.assertEqual(res.hard_constraints["status"], "valid")


if __name__ == "__main__":
    unittest.main(verbosity=2)
