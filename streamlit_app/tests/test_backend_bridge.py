"""PHASE 2 verification: the New GUI can reach the existing backend.

Run from ``streamlit_app``::

    python -m unittest tests.test_backend_bridge -v

These tests import only ``backend_bridge`` (no Streamlit), so they run without
starting the app. They never modify the backend: the protected-file check
compares the New GUI backend against the frozen Original Baseline.
"""
from __future__ import annotations

import hashlib
import sys
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = APP_DIR.parent
NEW_BACKEND = (PROJECT_DIR / "tournament_scheduler-main").resolve()
BASELINE_BACKEND = Path(r"P:\L3_S1\AI\TournaPro_Audit\Original_Baseline\tournament_scheduler-main")

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import backend_bridge  # noqa: E402

PROTECTED_FILES = [
    "genetic_algorithm.py",
    "memetic_algorithm.py",
    "greedy_baseline.py",
    "local_search.py",
    "problem_model.py",
    "scheduling/__init__.py",
    "scheduling/constraints.py",
    "scheduling/fitness.py",
    "scheduling/instance.py",
    "scheduling/objectives.py",
    "scheduling/schedule.py",
    "scheduling/export.py",
    "scheduling/attainable_range.py",
    "scheduling/sensitivity.py",
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class BackendAccessTests(unittest.TestCase):
    """Tests 1-6, 8: the bridge reaches a working engine on the default dataset."""

    @classmethod
    def setUpClass(cls):
        cls.api = backend_bridge.get_backend_api()
        cls.context, cls.validation, cls.metadata = backend_bridge.build_default_context()

    def test_backend_import(self):  # Test 1
        self.assertIsNotNone(self.api)

    def test_default_dataset_valid(self):  # Test 2
        result = self.api.validate_dataset(self.api.DEFAULT_DATASET_PATH)
        self.assertTrue(result["valid"], result.get("errors"))

    def test_default_context(self):  # Test 3
        self.assertIsNotNone(self.context.problem)
        self.assertIsNotNone(self.context.instance)
        self.assertIn("num_teams", self.context.metadata)

    def test_config_builders(self):  # Test 4
        ga = backend_bridge.build_ga_config({"population_size": 12})
        self.assertEqual(ga.population_size, 12)
        ma = backend_bridge.build_ma_config({"population_size": 12})
        self.assertEqual(ma.population_size, 12)
        with self.assertRaises(Exception):
            backend_bridge.build_ga_config({"not_a_real_key": 1})

    def test_greedy_smoke(self):  # Test 5
        result = backend_bridge.run_greedy(self.context)
        self.assertTrue(result.succeeded)
        self.assertIsNotNone(result.best_schedule)
        self.assertGreater(len(result.best_schedule), 0)

    def test_ga_smoke_tiny(self):  # Test 6
        config = backend_bridge.build_ga_config(
            {"population_size": 4, "num_elites": 1, "max_generations": 2}
        )
        result = backend_bridge.run_genetic(self.context, config)
        self.assertTrue(result.succeeded)
        self.assertIsNotNone(result.best_schedule)

    def test_memetic_smoke_tiny(self):  # Test 8
        config = backend_bridge.build_ma_config(
            {
                "population_size": 4,
                "num_elites": 1,
                "max_generations": 2,
                "ls_max_evals": 25,
                "ls_patience": 5,
                "ls_evals_per_generation": 5,
                "max_time_seconds": 120.0,
            }
        )
        result = backend_bridge.run_memetic(self.context, config)
        self.assertTrue(result.succeeded)
        self.assertIsNotNone(result.best_schedule)

    def test_backend_path_is_canonical(self):  # Test 9
        self.assertEqual(backend_bridge.backend_dir(), NEW_BACKEND)
        self.assertEqual(Path(self.api.__file__).resolve().parent, NEW_BACKEND)
        resolved = str(NEW_BACKEND).lower()
        self.assertNotIn("with old gui", resolved)
        self.assertNotIn("كل حاجه", resolved)
        self.assertNotIn("original_baseline", resolved)

    def test_initialization_is_idempotent(self):  # Test 10
        session: dict = {}
        self.assertEqual(backend_bridge.bootstrap_backend(session), "ready")
        first_context = session["backend_context"]
        keys_after_first = set(session)

        self.assertEqual(backend_bridge.bootstrap_backend(session), "ready")
        # No rebuild: the cached context object is reused on the second call.
        self.assertIs(session["backend_context"], first_context)
        # No duplicate state and no algorithm execution during bootstrap.
        self.assertEqual(set(session), keys_after_first)
        self.assertNotIn("results", session)


class ProtectedFilesTest(unittest.TestCase):
    """Test 7: every protected file is byte-identical to the frozen baseline."""

    def test_protected_files_match_baseline(self):
        if not BASELINE_BACKEND.exists():
            self.skipTest(f"Original baseline not available at {BASELINE_BACKEND}")
        for rel in PROTECTED_FILES:
            with self.subTest(file=rel):
                new_file = NEW_BACKEND / rel
                base_file = BASELINE_BACKEND / rel
                self.assertTrue(new_file.is_file(), f"missing in New GUI: {new_file}")
                self.assertTrue(base_file.is_file(), f"missing in baseline: {base_file}")
                new_hash = _sha256(new_file)
                base_hash = _sha256(base_file)
                print(f"\n[protected] {rel}\n  new-gui : {new_hash}\n  baseline: {base_hash}")
                self.assertEqual(new_hash, base_hash, f"protected file modified: {rel}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
