"""Schedule helpers shared by Results and Final Schedule.

Everything here is computed from the schedule rows themselves, so the same code works for the sample
schedule in data.py today and for real scheduler output. Backend rows carry identifiers, so they are
resolved into these display columns by ``backend_bridge.schedule_display_rows`` before being passed here.
"""
from collections.abc import Mapping

import pandas as pd
import streamlit as st
from backend_bridge import UNAVAILABLE, VENUE_ID_FIELD
from data import MATCHES

COLUMNS = ["Match", "Team A", "Team B", "Date", "Time", "Venue", "Court"]


def schedule_df(rows=None) -> pd.DataFrame:
    """Build the shared display frame.

    Backend rows may carry the internal :data:`VENUE_ID_FIELD` helper beside the visible columns. It is
    kept out of the frame — and therefore out of every rendered table and the CSV export — and attached to
    ``df.attrs`` instead, so :func:`evaluate` can still use the backend's own per-court identity without
    the value ever becoming a visible or exported column.
    """
    rows = rows if rows is not None else MATCHES
    df = pd.DataFrame(rows, columns=COLUMNS)
    df.attrs[VENUE_ID_FIELD] = [
        (row.get(VENUE_ID_FIELD) if isinstance(row, Mapping) else None) for row in rows
    ]
    return df


def _start_minutes(df: pd.DataFrame) -> pd.Series:
    day_index = {d: i for i, d in enumerate(dict.fromkeys(df["Date"]))}   # dates appear in chronological order
    hh_mm = df["Time"].str.split(":", expand=True).astype(int)
    return df["Date"].map(day_index) * 1440 + hh_mm[0] * 60 + hh_mm[1]


def team_slots(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (team, match) with the match start in minutes from the first day."""
    start = _start_minutes(df)
    a = df.assign(Team=df["Team A"], Start=start)
    b = df.assign(Team=df["Team B"], Start=start)
    return pd.concat([a, b], ignore_index=True)[["Team", "Match", "Date", "Time", "Start"]]


def _venue_ids(df: pd.DataFrame) -> list:
    """The internal per-row venue id carried on *df* (``None`` when not carried).

    The backend models every court as its own ``venue_id``, so this is the only value that can tell two
    courts of the same venue apart. It travels outside the visible columns (see :func:`schedule_df`).
    """
    carried = df[VENUE_ID_FIELD].tolist() if VENUE_ID_FIELD in df.columns else df.attrs.get(VENUE_ID_FIELD)
    if carried is None or len(carried) != len(df):
        return [None] * len(df)
    ids = []
    for value in carried:
        try:
            missing = value is None or pd.isna(value)
        except (TypeError, ValueError):
            missing = value is None
        text = "" if missing else str(value).strip()
        ids.append(text or None)
    return ids


def _court_keys(df: pd.DataFrame, venue_ids: list) -> list:
    """One ``(court identity, Date, Time)`` key per row, or ``None`` when the court is unknown.

    The unique ``venue_id`` is used when available. Otherwise a genuine ``Court`` value is used, which
    keeps existing sample/other schedules behaving as before. When neither is available the row's court
    cannot be identified, so it yields no key and is never counted (no fabricated conflict).
    """
    keys = []
    for (_, row), venue_id in zip(df.iterrows(), venue_ids):
        if venue_id:
            keys.append(("venue_id", venue_id, row["Date"], row["Time"]))
        elif row["Court"] != UNAVAILABLE:
            keys.append(("court", row["Venue"], row["Court"], row["Date"], row["Time"]))
        else:
            keys.append(None)
    return keys


def evaluate(df: pd.DataFrame) -> dict:
    """Conflict counts, minimum rest and matches per team for a schedule."""
    s = st.session_state
    slots = team_slots(df).sort_values(["Team", "Start"])
    team_conflicts = int(slots.duplicated(["Team", "Start"]).sum())

    court_keys = [key for key in _court_keys(df, _venue_ids(df)) if key is not None]
    venue_conflicts = len(court_keys) - len(set(court_keys))

    gaps = slots.groupby("Team")["Start"].diff().dropna() - s.t_duration
    per_team = slots.groupby("Team").size()
    per_day = slots.groupby(["Team", "Date"]).size()
    return {
        "matches": len(df), "teams": len(per_team),
        "team_conflicts": team_conflicts, "venue_conflicts": venue_conflicts,
        # False when no row carries a usable court identity, so the check is reported as not enforced
        # rather than as a verified zero.
        "venue_conflicts_enforced": bool(court_keys),
        "min_rest": int(gaps.min()) if len(gaps) else None,
        "max_per_day": int(per_day.max()) if len(per_day) else 0,
        "per_team": per_team,
    }


def constraint_table(df: pd.DataFrame) -> pd.DataFrame:
    """Hard-constraint results checked against the current setup preferences."""
    s, m = st.session_state, evaluate(df)

    def status(ok: bool, enforced: bool = True) -> str:
        return "Not enforced" if not enforced else "Pass" if ok else "Fail"

    rest_ok = m["min_rest"] is None or m["min_rest"] >= s.pref_rest
    rows = [
        ("No team plays twice at the same time", "0 conflicts", f"{m['team_conflicts']} conflicts", status(m["team_conflicts"] == 0)),
        ("No court is double-booked", "0 conflicts", f"{m['venue_conflicts']} conflicts",
         status(m["venue_conflicts"] == 0, m["venue_conflicts_enforced"])),
        ("Minimum rest between a team's matches", f"{s.pref_rest} min",
         "n/a" if m["min_rest"] is None else f"{m['min_rest']} min", status(rest_ok, s.pref_rest_on)),
        ("Maximum matches per team per day", f"{s.pref_max}", f"{m['max_per_day']}", status(m["max_per_day"] <= s.pref_max, s.pref_max_on)),
    ]
    return pd.DataFrame(rows, columns=["Constraint", "Requirement", "This schedule", "Status"])
