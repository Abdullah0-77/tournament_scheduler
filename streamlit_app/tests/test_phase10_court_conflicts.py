"""PHASE 10 verification: the Court-conflicts check uses the real per-court identity.

Run from ``streamlit_app``::

    python -m unittest tests.test_phase10_court_conflicts -v

The backend models every court as its own ``venue_id``, so two courts of the same
venue share a displayed venue name but have distinct ids. The display mapping
carries that raw id alongside each row as the internal ``VENUE_ID_FIELD`` helper
(kept out of the visible columns and the CSV export), and ``evaluate`` uses it as
the court identity, so matches on different courts of one venue are no longer
miscounted as court conflicts. Sample/other schedules that carry a genuine
``Court`` value keep their previous behaviour, and when neither a ``venue_id`` nor
a real ``Court`` is available the check is reported as not enforced instead of
fabricating conflicts.

The tests drive ``schedule_df``/``evaluate``/``constraint_table`` directly and,
for the end-to-end path, the real backend via ``backend_bridge`` with plain
dictionaries as the session — no Streamlit app starts and no on-disk dataset is
modified.
"""
from __future__ import annotations

import sys
import unittest
from contextlib import contextmanager
from datetime import date, time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import streamlit as st  # noqa: E402

import backend_bridge  # noqa: E402
from backend_bridge import UNAVAILABLE, VENUE_ID_FIELD  # noqa: E402
from components.schedule import COLUMNS, constraint_table, evaluate, schedule_df  # noqa: E402
from data import MATCHES  # noqa: E402

RESULTS_PAGE = APP_DIR / "views" / "results.py"
FINAL_PAGE = APP_DIR / "views" / "final.py"

# Session preferences ``evaluate``/``constraint_table`` read from ``st.session_state``.
GATED = {"t_duration": 60, "pref_rest": 90, "pref_rest_on": True, "pref_max": 3, "pref_max_on": True}

_COURT_ROW = "No court is double-booked"


@contextmanager
def _prefs(**overrides):
    """Run a block with the schedule preferences exposed as ``st.session_state``."""
    state = SimpleNamespace(**{**GATED, **overrides})
    with mock.patch.object(st, "session_state", state):
        yield


def _evaluate(df, **prefs):
    with _prefs(**prefs):
        return evaluate(df)


def _constraint_table(df, **prefs):
    with _prefs(**prefs):
        return constraint_table(df)


def _court_status(df, **prefs):
    table = _constraint_table(df, **prefs)
    return table[table["Constraint"] == _COURT_ROW].iloc[0]["Status"]


def _row(match, team_a, team_b, day, when, venue, court=UNAVAILABLE, venue_id=None):
    """One display row; ``venue_id`` is the internal helper when supplied."""
    row = {"Match": match, "Team A": team_a, "Team B": team_b,
           "Date": day, "Time": when, "Venue": venue, "Court": court}
    if venue_id is not None:
        row[VENUE_ID_FIELD] = venue_id
    return row


def _wizard_state(**overrides):
    """A small, fully valid Create-wizard state (4 teams; one 2-court venue)."""
    state = {
        "t_format": "Round robin",
        "t_name": "Court Cup",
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


class Phase10CourtConflictTests(unittest.TestCase):
    """Court-conflict identity, helper carriage and backward compatibility."""

    # --- 1: two courts of one venue at the same time are not a conflict ------

    def test_01_different_venue_ids_same_time_is_not_a_conflict(self):  # Case 1
        rows = [_row("M1", "A", "B", "Sat, Jun 14", "09:00", "Arena", venue_id="V01"),
                _row("M2", "C", "D", "Sat, Jun 14", "09:00", "Arena", venue_id="V02")]
        m = _evaluate(schedule_df(rows))
        self.assertEqual(m["venue_conflicts"], 0)
        self.assertTrue(m["venue_conflicts_enforced"])
        # The two rows genuinely share the displayed venue name...
        self.assertEqual(rows[0]["Venue"], rows[1]["Venue"])
        # ...but are distinct courts, so this is not a double-booking.
        self.assertNotEqual(rows[0][VENUE_ID_FIELD], rows[1][VENUE_ID_FIELD])

    # --- 2: the same court at the same time is one conflict ------------------

    def test_02_same_venue_id_same_time_is_a_conflict(self):  # Case 2
        rows = [_row("M1", "A", "B", "Sat, Jun 14", "09:00", "Arena", venue_id="V01"),
                _row("M2", "C", "D", "Sat, Jun 14", "09:00", "Arena", venue_id="V01")]
        m = _evaluate(schedule_df(rows))
        self.assertEqual(m["venue_conflicts"], 1)
        self.assertTrue(m["venue_conflicts_enforced"])

    # --- 3: different dates on the same court do not clash -------------------

    def test_03_same_venue_id_different_dates_no_conflict(self):  # Case 3
        rows = [_row("M1", "A", "B", "Sat, Jun 14", "09:00", "Arena", venue_id="V01"),
                _row("M2", "C", "D", "Sun, Jun 15", "09:00", "Arena", venue_id="V01")]
        self.assertEqual(_evaluate(schedule_df(rows))["venue_conflicts"], 0)

    # --- 4: different times on the same court do not clash -------------------

    def test_04_same_venue_id_different_times_no_conflict(self):  # Case 4
        rows = [_row("M1", "A", "B", "Sat, Jun 14", "09:00", "Arena", venue_id="V01"),
                _row("M2", "C", "D", "Sat, Jun 14", "10:30", "Arena", venue_id="V01")]
        self.assertEqual(_evaluate(schedule_df(rows))["venue_conflicts"], 0)

    # --- 5: sample schedules with a real Court keep their behaviour ----------

    def test_05_real_court_values_preserve_behaviour(self):  # Case 5
        # A genuine double-booking (same venue, court, date and time) still counts...
        clash = [_row("M1", "A", "B", "Sat, Jun 14", "09:00", "Arena North", court="Court 1"),
                 _row("M2", "C", "D", "Sat, Jun 14", "09:00", "Arena North", court="Court 1")]
        self.assertEqual(_evaluate(schedule_df(clash))["venue_conflicts"], 1)
        # ...while two real courts of the same venue at the same time do not.
        ok = [_row("M1", "A", "B", "Sat, Jun 14", "09:00", "Arena North", court="Court 1"),
              _row("M2", "C", "D", "Sat, Jun 14", "09:00", "Arena North", court="Court 2")]
        m = _evaluate(schedule_df(ok))
        self.assertEqual(m["venue_conflicts"], 0)
        self.assertTrue(m["venue_conflicts_enforced"])

        # The bundled sample schedule is unchanged: the new check equals the
        # legacy ``Venue, Court, Date, Time`` duplicate count exactly.
        sample = schedule_df()
        legacy = int(sample.duplicated(["Venue", "Court", "Date", "Time"]).sum())
        self.assertEqual(_evaluate(sample)["venue_conflicts"], legacy)
        self.assertEqual(len(sample), len(MATCHES))

    # --- 6: no court identity available → not enforced, never fabricated -----

    def test_06_missing_venue_id_and_unavailable_court_are_not_a_conflict(self):  # Case 6
        rows = [_row("M1", "A", "B", "Sat, Jun 14", "09:00", "Arena"),
                _row("M2", "C", "D", "Sat, Jun 14", "09:00", "Arena")]
        m = _evaluate(schedule_df(rows))
        self.assertEqual(m["venue_conflicts"], 0)
        self.assertFalse(m["venue_conflicts_enforced"])
        # The check is reported as not enforced rather than as a verified zero.
        self.assertEqual(_court_status(schedule_df(rows)), "Not enforced")

    # --- 7: the helper is not a visible column -------------------------------

    def test_07_helper_not_in_visible_columns(self):  # Case 7
        rows = [_row("M1", "A", "B", "Sat, Jun 14", "09:00", "Arena", venue_id="V01")]
        for df in (schedule_df(rows), schedule_df(), schedule_df([])):
            self.assertNotIn(VENUE_ID_FIELD, df.columns)
            self.assertEqual(list(df.columns), list(COLUMNS))
            self.assertFalse([c for c in df.columns if str(c).startswith("_")])

    # --- 8: the helper is not exported ---------------------------------------

    def test_08_helper_not_in_csv_export(self):  # Case 8
        rows = [_row("M1", "A", "B", "Sat, Jun 14", "09:00", "Arena", venue_id="V01")]
        csv = schedule_df(rows).to_csv(index=False)
        self.assertNotIn(VENUE_ID_FIELD, csv)
        self.assertNotIn("V01", csv)          # the raw id never leaks either
        self.assertIn("Arena", csv)           # the visible venue name still exports

    # --- 9: Results and Final share the same constraint calculation ----------

    def test_09_results_and_final_share_the_constraint_calculation(self):  # Case 9
        for page in (RESULTS_PAGE, FINAL_PAGE):
            source = page.read_text(encoding="utf-8")
            self.assertIn("from components.schedule import", source)
            self.assertIn("constraint_table", source)
            self.assertIn("constraint_table(", source)
        # Results additionally shows the shared ``evaluate`` numbers directly.
        self.assertIn("evaluate", RESULTS_PAGE.read_text(encoding="utf-8"))

        # The shared table reports the real conflict state in both directions.
        clash = schedule_df([_row("M1", "A", "B", "Sat, Jun 14", "09:00", "Arena", venue_id="V01"),
                             _row("M2", "C", "D", "Sat, Jun 14", "09:00", "Arena", venue_id="V01")])
        self.assertEqual(_court_status(clash), "Fail")
        roomy = schedule_df([_row("M1", "A", "B", "Sat, Jun 14", "09:00", "Arena", venue_id="V01"),
                             _row("M2", "C", "D", "Sat, Jun 14", "09:00", "Arena", venue_id="V02")])
        self.assertEqual(_court_status(roomy), "Pass")

    # --- extra: genuine conflicts are never hidden ---------------------------

    def test_10_genuine_conflict_is_reported_not_hidden(self):
        rows = [_row("M1", "A", "B", "Sat, Jun 14", "09:00", "Arena", venue_id="V01"),
                _row("M2", "C", "D", "Sat, Jun 14", "09:00", "Arena", venue_id="V01"),
                _row("M3", "E", "F", "Sat, Jun 14", "09:00", "Arena", venue_id="V01")]
        m = _evaluate(schedule_df(rows))
        self.assertEqual(m["venue_conflicts"], 2)     # two matches beyond the first
        self.assertEqual(_court_status(schedule_df(rows)), "Fail")

    # --- extra: only rows with a usable identity are counted -----------------

    def test_11_partial_identity_counts_only_known_courts(self):
        rows = [_row("M1", "A", "B", "Sat, Jun 14", "09:00", "Arena", venue_id="V01"),
                _row("M2", "C", "D", "Sat, Jun 14", "09:00", "Arena", venue_id="V01"),
                # No id and no Court → unknown court, must not join any group.
                _row("M3", "E", "F", "Sat, Jun 14", "09:00", "Arena"),
                _row("M4", "G", "H", "Sat, Jun 14", "09:00", "Arena")]
        m = _evaluate(schedule_df(rows))
        self.assertEqual(m["venue_conflicts"], 1)
        self.assertTrue(m["venue_conflicts_enforced"])

    # --- extra: the other metrics are untouched ------------------------------

    def test_12_non_court_metrics_are_unchanged(self):
        rows = [_row("M1", "Alpha", "Beta", "Sat, Jun 14", "09:00", "Arena", venue_id="V01"),
                _row("M2", "Gamma", "Delta", "Sat, Jun 14", "10:30", "Arena", venue_id="V02")]
        m = _evaluate(schedule_df(rows))
        # Same teams never share a start; four distinct teams across two matches.
        self.assertEqual(m["team_conflicts"], 0)
        self.assertEqual(m["matches"], 2)
        self.assertEqual(m["teams"], 4)
        self.assertEqual(m["max_per_day"], 1)


class Phase10IntegrationTests(unittest.TestCase):
    """The real display pipeline carries the venue id end to end."""

    def setUp(self):
        self.api = backend_bridge.get_backend_api()
        self.session: dict = {}

    def tearDown(self):
        backend_bridge.cleanup_upload_root(self.session.get("active_upload_root"))

    def _session(self) -> dict:
        session = self.session
        session.clear()
        activated, error = backend_bridge.activate_created_dataset(session, _wizard_state())
        self.assertTrue(activated, error)
        return session

    def test_13_real_context_two_courts_one_venue(self):
        session = self._session()
        context = session["backend_context"]
        venues = context.data["venues"]
        ids = list(venues["venue_id"])
        names = list(venues["venue_name"])
        # One venue, two courts → two ids sharing one displayed name.
        self.assertGreaterEqual(len(ids), 2)
        self.assertEqual(names[0], names[1])

        slot = str(context.data["time_slots"]["slot_id"].iloc[0])
        day = "2025-06-14"
        source = [
            {"match_id": "M1", "team_a": "T01", "team_b": "T02", "date": day, "slot_id": slot, "venue_id": ids[0]},
            {"match_id": "M2", "team_a": "T03", "team_b": "T04", "date": day, "slot_id": slot, "venue_id": ids[1]},
        ]
        rows = backend_bridge.schedule_display_rows(context, source)
        # The helper rides along, outside the visible columns.
        self.assertEqual(rows[0][VENUE_ID_FIELD], ids[0])
        self.assertEqual(rows[1][VENUE_ID_FIELD], ids[1])
        self.assertEqual(rows[0]["Venue"], rows[1]["Venue"])
        self.assertEqual(rows[0]["Court"], UNAVAILABLE)

        df = schedule_df(rows)
        self.assertEqual(list(df.columns), list(COLUMNS))
        self.assertNotIn(VENUE_ID_FIELD, df.to_csv(index=False))
        self.assertEqual(_evaluate(df)["venue_conflicts"], 0)

        # The same court twice at the same time is a genuine conflict.
        clash = backend_bridge.schedule_display_rows(context, [
            {**source[0], "venue_id": ids[0]},
            {**source[1], "venue_id": ids[0]},
        ])
        self.assertEqual(_evaluate(schedule_df(clash))["venue_conflicts"], 1)

    def test_14_session_accessor_rows_carry_the_helper(self):
        session = self._session()
        context = session["backend_context"]
        ids = list(context.data["venues"]["venue_id"])
        slot = str(context.data["time_slots"]["slot_id"].iloc[0])

        class _FakeResult:
            succeeded = True

            def __init__(self):
                self.best_schedule = [
                    {"match_id": "M1", "team_a": "T01", "team_b": "T02", "date": "2025-06-14",
                     "slot_id": slot, "venue_id": ids[0]},
                    {"match_id": "M2", "team_a": "T03", "team_b": "T04", "date": "2025-06-14",
                     "slot_id": slot, "venue_id": ids[1]},
                ]

            def to_dict(self):
                return {"best_schedule": self.best_schedule, "succeeded": True}

        session.update({"algorithm": "Greedy", "run_counter": 0, "gen_requested": False,
                        "results": None, "last_run": None, "selected_schedule": None})
        with mock.patch.object(backend_bridge, "run_greedy", return_value=_FakeResult()):
            record = backend_bridge.execute_selection(session)
        self.assertIn("GreedyBaseline", record.get("results") or {})

        rows = backend_bridge.current_schedule_rows(session, "GreedyBaseline")
        self.assertTrue(all(VENUE_ID_FIELD in row for row in rows))
        self.assertEqual(_evaluate(schedule_df(rows))["venue_conflicts"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
