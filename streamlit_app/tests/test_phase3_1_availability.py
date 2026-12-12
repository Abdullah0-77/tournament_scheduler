"""PHASE 3.1 verification: Availability handling in the Create workflow.

The New GUI Availability grid cannot be mapped onto the backend availability
model, so it must be reported as unsupported and must never influence the
generated dataset. These tests prove that behaviour without starting Streamlit
or touching the real project datasets.

Run from ``streamlit_app``::

    python -m unittest tests.test_phase3_1_availability -v
"""
from __future__ import annotations

import inspect
import sys
import unittest
from datetime import date, time
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import backend_bridge  # noqa: E402


def _wizard_state(**overrides):
    """A small, fully valid Create-wizard state (4 teams -> single round robin)."""
    state = {
        "t_format": "Round robin",
        "t_name": "Availability Cup",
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
        "avail": {},
    }
    state.update(overrides)
    return state


class AvailabilityUnsupportedTests(unittest.TestCase):
    def test_flag_marks_customization_unsupported(self):
        self.assertIs(backend_bridge.AVAILABILITY_MAPPING_SUPPORTED, False)

    def test_notice_is_clear_and_reassuring(self):
        note = backend_bridge.AVAILABILITY_UNSUPPORTED_NOTE.lower()
        self.assertIn("not supported", note)
        self.assertIn("never applied", note)
        self.assertIn("preview", note)

    def test_grid_selections_never_become_records(self):
        # Mark cells unavailable (2) and preferred (1); none may reach the dataset.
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

    def test_grid_selections_do_not_change_dataset_signature(self):
        base, _ = backend_bridge.build_create_dataset(_wizard_state())
        marked, _ = backend_bridge.build_create_dataset(
            _wizard_state(avail={f"{r},{c}": 2 for r in range(6) for c in range(8)}))
        self.assertEqual(backend_bridge.dataset_signature(base),
                         backend_bridge.dataset_signature(marked))

    def test_grid_selections_do_not_affect_backend_context(self):
        session: dict = {}
        grid = {f"{r},{c}": 2 for r in range(6) for c in range(8)}  # everything unavailable in the UI
        activated, error = backend_bridge.activate_created_dataset(session, _wizard_state(avail=grid))
        self.assertTrue(activated, error)
        availability = session["backend_context"].problem["team_availability"]
        self.assertTrue(availability)
        self.assertTrue(all(availability.values()), "grid selections must not restrict the backend")

    def test_create_view_disables_grid_and_warns(self):
        try:
            from views import create
        except ImportError as exc:  # Streamlit not installed in this environment
            self.skipTest(f"Streamlit unavailable: {exc}")
        source = inspect.getsource(create._availability)
        self.assertIn("AVAILABILITY_MAPPING_SUPPORTED", source)
        self.assertIn("disabled=not supported", source)
        self.assertIn("st.warning", source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
