"""Regression checks for the revised Create wizard flow.

Run from ``streamlit_app``::

    python -m unittest tests.test_phase3_1_availability -v
"""
from __future__ import annotations

import inspect
import sys
import unittest
from datetime import date, time
from pathlib import Path
from unittest import mock

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import backend_bridge  # noqa: E402
from data import CREATE_HEADINGS, CREATE_STEPS  # noqa: E402


def _wizard_state(**overrides):
    """A small, fully valid Create-wizard state (4 teams -> single round robin)."""
    state = {
        "t_format": "Round robin",
        "t_name": "Setup Cup",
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


class CreateWorkflowTests(unittest.TestCase):
    def test_setup_steps_go_directly_from_dates_to_preferences(self):
        self.assertEqual(CREATE_STEPS, ["Details", "Teams", "Venues", "Dates & slots", "Preferences"])
        self.assertEqual(len(CREATE_HEADINGS), len(CREATE_STEPS))
        self.assertEqual(CREATE_HEADINGS[3][0], "Dates and time slots")
        self.assertEqual(CREATE_HEADINGS[4][0], "Scheduling preferences")

    def test_create_page_has_no_availability_step_or_grid(self):
        try:
            from views import create
        except ImportError as exc:  # Streamlit not installed in this environment
            self.skipTest(f"Streamlit unavailable: {exc}")
        source = inspect.getsource(create)
        self.assertFalse(hasattr(create, "_availability"))
        for marker in ("avail_grid", "panel_avail", "SLOT_LABELS", "AV_SYMBOL"):
            self.assertNotIn(marker, source)

    def test_navigation_moves_from_dates_to_preferences_and_back(self):
        try:
            from components import setup
        except ImportError as exc:  # Streamlit not installed in this environment
            self.skipTest(f"Streamlit unavailable: {exc}")
        session = {"setup_step": 3}
        with mock.patch.object(setup.st, "session_state", session), mock.patch.object(setup, "go") as go:
            setup._next("setup_step", len(CREATE_STEPS) - 1, "review")
            self.assertEqual(session["setup_step"], 4)
            self.assertEqual(CREATE_STEPS[session["setup_step"]], "Preferences")
            setup._back("setup_step")
            self.assertEqual(session["setup_step"], 3)
            self.assertEqual(CREATE_STEPS[session["setup_step"]], "Dates & slots")
            setup._next("setup_step", len(CREATE_STEPS) - 1, "review")
            setup._next("setup_step", len(CREATE_STEPS) - 1, "review")
            go.assert_called_once_with("review")

    def test_legacy_availability_state_is_removed_and_step_is_migrated(self):
        try:
            import state
        except ImportError as exc:  # Streamlit not installed in this environment
            self.skipTest(f"Streamlit unavailable: {exc}")
        for old_step, expected_step in ((4, 3), (5, 4)):
            session = {"setup_step": old_step, "avail": {"0,0": 2}}
            with mock.patch.object(state.st, "session_state", session):
                state.init()
            self.assertNotIn("avail", session)
            self.assertEqual(session["setup_step"], expected_step)

    def test_legacy_availability_state_never_becomes_records(self):
        # Legacy values are ignored; no team-availability restrictions are introduced.
        grid = {"0,0": 2, "0,1": 2, "1,2": 2, "2,3": 1, "3,4": 2, "4,5": 2, "5,6": 2}
        data, errors = backend_bridge.build_create_dataset(_wizard_state(avail=grid))
        self.assertEqual(errors, [])
        self.assertIsNotNone(data)

        availability = data["team_availability"]
        self.assertTrue((availability["is_available"] == 1).all())
        # Every team is present for every (date, slot) pair — no gaps, no extra marks.
        expected = data["config"]["num_teams"] * data["config"]["calendar_span_days"] \
            * data["config"]["num_slots_per_day"]
        self.assertEqual(len(availability), expected)
        # "Preferred" must not be translated into invented preferences.
        self.assertTrue(data["preferences"].empty)

    def test_legacy_availability_state_does_not_change_dataset_signature(self):
        base, _ = backend_bridge.build_create_dataset(_wizard_state())
        marked, _ = backend_bridge.build_create_dataset(
            _wizard_state(avail={f"{r},{c}": 2 for r in range(6) for c in range(8)}))
        self.assertEqual(backend_bridge.dataset_signature(base),
                         backend_bridge.dataset_signature(marked))

    def test_legacy_availability_state_does_not_restrict_backend_context(self):
        session: dict = {}
        grid = {f"{r},{c}": 2 for r in range(6) for c in range(8)}
        activated, error = backend_bridge.activate_created_dataset(session, _wizard_state(avail=grid))
        self.assertTrue(activated, error)
        availability = session["backend_context"].problem["team_availability"]
        self.assertTrue(availability)
        self.assertTrue(all(availability.values()), "grid selections must not restrict the backend")

    def test_venue_opening_hours_still_restrict_slots(self):
        state = _wizard_state(
            d_open=time(9, 0),
            d_close=time(15, 0),
            venues=[{"name": "Arena", "courts": 1, "hours": "10:00–13:00", "available": True}],
        )
        data, errors = backend_bridge.build_create_dataset(state)
        self.assertEqual(errors, [])
        self.assertIsNotNone(data)

        slot_starts = data["time_slots"].set_index("slot_id")["start_time"]
        rows = data["venue_availability"]
        open_starts = set(rows.loc[rows["is_available"] == 1, "slot_id"].map(slot_starts))
        self.assertEqual(open_starts, {"10:15", "11:30"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
