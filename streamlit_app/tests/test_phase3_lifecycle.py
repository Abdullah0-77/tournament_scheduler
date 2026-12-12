"""PHASE 3 verification: Create / Upload / lifecycle / Review integration.

Run from ``streamlit_app``::

    python -m unittest tests.test_phase3_lifecycle -v

These tests exercise the real backend through ``backend_bridge`` using plain
dictionaries as session objects, so no Streamlit app is started and the real
project datasets on disk are never modified. Temporary upload directories are
created under the system temp folder and removed again.
"""
from __future__ import annotations

import io
import json
import sys
import unittest
import zipfile
from datetime import date, time
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import backend_bridge  # noqa: E402
from data import TEAMS_SEED  # noqa: E402

CSV_NAMES = ["teams", "matches", "venues", "time_slots",
             "team_availability", "venue_availability", "preferences"]


def _wizard_state(**overrides):
    """A small, fully valid Create-wizard state (4 teams -> single round robin)."""
    state = {
        "t_format": "Round robin",
        "t_name": "Test Cup",
        "t_sport": "Basketball",
        "t_tz": "UTC−05:00 Eastern Time",
        "t_duration": 60,
        "t_buffer": 15,
        "t_notes": "",
        "teams": ["Alpha", "Beta", "Gamma", "Delta"],
        "venues": [{"name": "Arena", "courts": 2, "hours": "08:00–18:00", "available": True}],
        "d_start": date(2025, 6, 14),
        "d_end": date(2025, 6, 15),
        "d_open": time(9, 0),
        "d_close": time(18, 0),
        "pref_rest": 90,
        "pref_rest_on": True,
    }
    state.update(overrides)
    return state


def _valid_dataset():
    data, errors = backend_bridge.build_create_dataset(_wizard_state())
    if errors or data is None:
        raise AssertionError(f"test fixture is not valid: {errors}")
    return data


def _dataset_from_state(state):
    data, errors = backend_bridge.build_create_dataset(state)
    if errors or data is None:
        raise AssertionError(f"test fixture is not valid: {errors}")
    return data


def _zip_bytes(data=None, *, prefix="", omit=(), override=None):
    """Serialize a dataset dictionary into an in-memory ZIP archive."""
    data = data if data is not None else _valid_dataset()
    override = override or {}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in CSV_NAMES:
            if name in omit:
                continue
            text = override.get(name, data[name].to_csv(index=False))
            archive.writestr(f"{prefix}{name}.csv", text)
        if "config" not in omit:
            archive.writestr(f"{prefix}config.json",
                             override.get("config", json.dumps(data["config"])))
    return buffer.getvalue()


class Phase3Tests(unittest.TestCase):
    def setUp(self):
        self.session: dict = {}

    def tearDown(self):
        backend_bridge.cleanup_upload_root(self.session.get("active_upload_root"))

    # --- Create ---------------------------------------------------------------

    def test_01_successful_dataset_creation(self):  # Test 1
        activated, error = backend_bridge.activate_created_dataset(self.session, _wizard_state())
        self.assertTrue(activated, error)
        self.assertIsNone(error)
        self.assertEqual(self.session["dataset_source"], "created")
        self.assertTrue(self.session["dataset_key"].startswith("created:"))
        self.assertIsNotNone(self.session["backend_context"])
        validation = self.session["backend_validation"]
        self.assertTrue(validation["valid"], validation.get("errors"))
        self.assertEqual(validation["metadata"]["num_teams"], 4)
        self.assertEqual(validation["metadata"]["num_matches"], 6)

    def test_02_invalid_dataset_creation(self):  # Test 2
        data, errors = backend_bridge.build_create_dataset(_wizard_state(t_format="Knockout"))
        self.assertIsNone(data)
        self.assertTrue(errors)
        activated, error = backend_bridge.activate_created_dataset(self.session, _wizard_state(teams=["Only One"]))
        self.assertFalse(activated)
        self.assertTrue(error)
        self.assertNotIn("backend_context", self.session)

    # --- Upload ---------------------------------------------------------------

    def test_03_successful_upload_and_activation(self):  # Test 3
        result = backend_bridge.process_upload(self.session, name="cup.zip", data=_zip_bytes())
        self.assertEqual(result["status"], "ready", result.get("error"))
        self.assertEqual(self.session["dataset_source"], "uploaded")
        self.assertTrue(self.session["dataset_key"].startswith("uploaded:"))
        self.assertIsNotNone(self.session["backend_context"])
        self.assertTrue(self.session["backend_validation"]["valid"])

    def test_04_missing_required_files(self):  # Test 4
        result = backend_bridge.process_upload(self.session, name="cup.zip", data=_zip_bytes(omit=("config",)))
        self.assertEqual(result["status"], "incomplete")
        self.assertNotIn("backend_context", self.session)

    def test_05_invalid_csv_schema(self):  # Test 5
        bad_teams = "team_id,team_name\nT01,Alpha\nT02,Beta\nT03,Gamma\nT04,Delta\n"  # no minimum_rest_hours
        result = backend_bridge.process_upload(
            self.session, name="cup.zip", data=_zip_bytes(override={"teams": bad_teams}))
        self.assertEqual(result["status"], "invalid", result.get("error"))
        self.assertNotIn("backend_context", self.session)

    def test_06_unsafe_zip_path_rejected(self):  # Test 6
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("../escape.csv", "boom")
        result = backend_bridge.process_upload(self.session, name="evil.zip", data=buffer.getvalue())
        self.assertEqual(result["status"], "archive_error")
        self.assertIn("unsafe", (result["error"] or "").lower())
        self.assertNotIn("backend_context", self.session)

    def test_07_failed_upload_preserves_active_dataset(self):  # Test 7
        first = backend_bridge.process_upload(self.session, name="good.zip", data=_zip_bytes())
        self.assertEqual(first["status"], "ready", first.get("error"))
        key, context = self.session["dataset_key"], self.session["backend_context"]

        bad = backend_bridge.process_upload(self.session, name="bad.zip", data=_zip_bytes(omit=("config",)))
        self.assertNotEqual(bad["status"], "ready")
        self.assertEqual(self.session["dataset_key"], key)
        self.assertIs(self.session["backend_context"], context)

    # --- Lifecycle ------------------------------------------------------------

    def test_08_failed_creation_preserves_active_dataset(self):  # Test 8
        first = backend_bridge.process_upload(self.session, name="good.zip", data=_zip_bytes())
        self.assertEqual(first["status"], "ready", first.get("error"))
        key, context = self.session["dataset_key"], self.session["backend_context"]

        activated, error = backend_bridge.activate_created_dataset(
            self.session, _wizard_state(t_format="Group stage"))
        self.assertFalse(activated)
        self.assertTrue(error)
        self.assertEqual(self.session["dataset_key"], key)
        self.assertIs(self.session["backend_context"], context)

    def test_09_dataset_switching_updates_key(self):  # Test 9
        a = _zip_bytes(_valid_dataset())
        b = _zip_bytes(_dataset_from_state(_wizard_state(teams=["A", "B", "C"])))
        backend_bridge.process_upload(self.session, name="a.zip", data=a)
        first_key = self.session["dataset_key"]
        second = backend_bridge.process_upload(self.session, name="b.zip", data=b)
        self.assertEqual(second["status"], "ready", second.get("error"))
        self.assertNotEqual(self.session["dataset_key"], first_key)
        self.assertTrue(self.session["dataset_key"].startswith("uploaded:"))

    def test_10_results_invalidated_after_switch(self):  # Test 10
        backend_bridge.process_upload(self.session, name="a.zip", data=_zip_bytes())
        self.session["results"] = {"dataset_key": self.session["dataset_key"], "value": 1}
        self.session["selected_schedule"] = "schedule-a"
        self.session["up_query"] = "Alpha"

        backend_bridge.process_upload(self.session, name="b.zip",
                                      data=_zip_bytes(_dataset_from_state(_wizard_state(teams=["A", "B", "C"]))))
        self.assertIsNone(self.session["results"])
        self.assertIsNone(self.session["selected_schedule"])
        self.assertNotIn("up_query", self.session)

    def test_11_reruns_do_not_rebuild_or_reactivate(self):  # Test 11
        # Upload: a repeated call with identical content returns the cached result.
        payload = _zip_bytes()
        first = backend_bridge.process_upload(self.session, name="a.zip", data=payload)
        key = self.session["dataset_key"]
        second = backend_bridge.process_upload(self.session, name="a.zip", data=payload)
        self.assertIs(first, second)
        self.assertEqual(self.session["dataset_key"], key)

        # Create: an unchanged wizard is not rebuilt or reactivated.
        state = _wizard_state()
        activated, error = backend_bridge.activate_created_dataset(self.session, state)
        self.assertTrue(activated, error)
        created_key = self.session["dataset_key"]
        created_context = self.session["backend_context"]
        again, error2 = backend_bridge.activate_created_dataset(self.session, state)
        self.assertFalse(again)
        self.assertIsNone(error2)
        self.assertEqual(self.session["dataset_key"], created_key)
        self.assertIs(self.session["backend_context"], created_context)

    # --- Review ---------------------------------------------------------------

    def test_12_review_reads_active_dataset_not_sample_constants(self):  # Test 12
        # No active dataset -> nothing to show.
        self.assertIsNone(backend_bridge.active_dataset_summary({}))

        backend_bridge.activate_created_dataset(self.session, _wizard_state())
        summary = backend_bridge.active_dataset_summary(self.session)
        self.assertIsNotNone(summary)
        self.assertEqual(summary["source"], "Created in setup")
        self.assertEqual(summary["num_teams"], 4)
        self.assertEqual(summary["num_matches"], 6)
        self.assertEqual(summary["key"], self.session["dataset_key"])
        # The sample seed (8 teams) must never leak into the active-dataset panel.
        self.assertNotEqual(summary["num_teams"], len(TEAMS_SEED))

        # An active dataset with no validation metadata reports unavailable values.
        empty_session = {"backend_context": object(), "dataset_source": "uploaded"}
        blank = backend_bridge.active_dataset_summary(empty_session)
        self.assertEqual(blank["name"], backend_bridge.UNAVAILABLE)
        self.assertIsNone(blank["num_teams"])

    def test_13_review_module_imports_and_uses_bridge(self):
        """The Review page must import cleanly and render the bridge summary."""
        try:
            from views import review
        except ImportError as exc:  # Streamlit not installed in this environment
            self.skipTest(f"Streamlit unavailable: {exc}")
        self.assertTrue(hasattr(review, "_active_dataset_section"))
        # No stale dependency on the retired upload CSV parser.
        self.assertFalse(hasattr(review, "parse_upload"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
