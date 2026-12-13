
from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from data_loader import resolve_dataset_path


class InstanceDataError(ValueError):
    pass


@dataclass(frozen=True)
class Team:

    team_id: str
    team_name: str
    minimum_rest_hours: float


@dataclass(frozen=True)
class Match:

    match_id: str
    round_id: int | None
    team_a: str
    team_b: str


@dataclass(frozen=True)
class Venue:

    venue_id: str
    name: str


@dataclass(frozen=True)
class TimeSlot:

    slot_id: str
    slot_number: int
    start_time: time
    duration_minutes: int


@dataclass(frozen=True)
class Preference:

    team_id: str
    preferred_slot: str | None
    preferred_venue: str | None
    weight: float


@dataclass(frozen=True)
class Instance:

    teams: dict[str, Team]
    matches: dict[str, Match]
    venues: dict[str, Venue]
    slots: dict[str, TimeSlot]
    dates: tuple[date, ...]
    team_availability: dict[tuple[str, date, str], bool]
    venue_availability: dict[tuple[str, date, str], bool]
    preferences: tuple[Preference, ...]
    config: dict[str, Any]
    fixed_rounds: bool
    preference_evaluation: str
    preference_mode: str = "strict"
    s1_mode: str = "jain_cv"
    s1_target_factor: float = 2.0
    round_dates_fixed: bool = False
    round_dates: dict[int, frozenset[date]] | None = None


def _read_csv(folder: Path, name: str, required: set[str], allow_empty: bool = False) -> list[dict[str, str]]:
    path = folder / f"{name}.csv"
    if not path.is_file():
        raise InstanceDataError(f"Missing required source file: {path.name}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = set(reader.fieldnames or [])
        missing = required - headers
        if missing:
            raise InstanceDataError(f"{path.name} missing columns: {sorted(missing)}")
        rows = list(reader)
    if not rows and not allow_empty:
        raise InstanceDataError(f"{path.name} must contain at least one data row")
    for number, row in enumerate(rows, start=2):
        for column in required:
            value = row.get(column)
            if value is None or not value.strip():
                raise InstanceDataError(f"{path.name}:{number} has an empty {column}")
    return rows


def _identifier(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InstanceDataError(f"{label} must be a non-empty string")
    return value.strip()


def _integer(value: str, label: str, minimum: int | None = None) -> int:
    if not re.fullmatch(r"[+-]?\d+", str(value).strip()):
        raise InstanceDataError(f"{label} must be an integer: {value!r}")
    result = int(value)
    if minimum is not None and result < minimum:
        raise InstanceDataError(f"{label} must be at least {minimum}")
    return result


def _number(value: str, label: str, minimum: float | None = None) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise InstanceDataError(f"{label} must be numeric: {value!r}") from exc
    if not math.isfinite(result) or (minimum is not None and result < minimum):
        raise InstanceDataError(f"{label} must be finite and at least {minimum}")
    return result


def _parse_date(value: str, label: str) -> date:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise InstanceDataError(f"{label} must use YYYY-MM-DD: {value!r}")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise InstanceDataError(f"{label} is not a valid date: {value!r}") from exc


def _unique(items: list[Any], key: Any, label: str) -> None:
    seen: set[Any] = set()
    for item in items:
        value = key(item)
        if value in seen:
            raise InstanceDataError(f"Duplicate {label}: {value!r}")
        seen.add(value)


def _check_config(config: dict[str, Any], counts: dict[str, int]) -> bool:
    legacy_benchmark = (counts["num_teams"] == 18 and counts["num_matches"] == 153
                        and config.get("tournament_format", "single_round_robin") == "single_round_robin")
    for key, actual in counts.items():
        if key in config and _integer(config[key], f"config.{key}", 1) != actual:
            raise InstanceDataError(f"config.{key} does not match the loaded data ({actual})")
    default_duration = _integer(config.get("match_duration_minutes", 90), "config.match_duration_minutes", 1)
    _ = default_duration
    if config.get("tournament_format", "single_round_robin") != "single_round_robin":
        raise InstanceDataError("Only single_round_robin is supported")
    if "rounds_fixed" in config:
        if not isinstance(config["rounds_fixed"], bool):
            raise InstanceDataError("config.rounds_fixed must be true or false")
        fixed_rounds = config["rounds_fixed"]
    elif config.get("tournament_format") == "single_round_robin" and counts["num_teams"] == 18:

        fixed_rounds = True
    else:
        raise InstanceDataError("config.rounds_fixed must be explicit for generated/custom instances")
    if "timezone" not in config and not legacy_benchmark:
        raise InstanceDataError("config.timezone must be explicit; use null for one timezone-free local clock")
    timezone_name = config.get("timezone")
    if timezone_name is not None:
        try:
            ZoneInfo(str(timezone_name))
        except ZoneInfoNotFoundError as exc:
            raise InstanceDataError(f"Unknown IANA timezone in config: {timezone_name!r}") from exc
    return fixed_rounds


def _derive_round_dates(folder: Path, matches: dict[str, Match], config: dict[str, Any],
                       dates: list[date]) -> dict[int, frozenset[date]]:
    reference = folder / "feasible_schedule.csv"
    by_round: dict[int, set[date]] = defaultdict(set)
    if reference.is_file():
        with reference.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            headers = set(reader.fieldnames or [])
            if not {"match_id", "date"} <= headers or not ({"round", "round_id"} & headers):
                raise InstanceDataError("feasible_schedule.csv requires match_id, date, and round/round_id columns")
            rows = list(reader)
        occurrences: Counter[str] = Counter()
        for number, row in enumerate(rows, start=2):
            match_id = row["match_id"].strip()
            if match_id not in matches:
                raise InstanceDataError(f"feasible_schedule.csv:{number} has unknown match_id {match_id!r}")
            raw_round = row.get("round_id") or row.get("round")
            round_id = _integer(raw_round, f"feasible_schedule.csv:{number} round", 1)
            if round_id != matches[match_id].round_id:
                raise InstanceDataError(f"feasible_schedule.csv:{number} round disagrees with matches.csv")
            by_round[round_id].add(_parse_date(row["date"], f"feasible_schedule.csv:{number} date"))
            occurrences[match_id] += 1
        if not rows or any(occurrences[match_id] != 1 for match_id in matches):
            raise InstanceDataError("feasible_schedule.csv must assign every required match exactly once")
    else:
        interval = _integer(config.get("round_interval_hours"), "config.round_interval_hours", 1)
        first = (_parse_date(str(config["first_round_date"]), "config.first_round_date")
                 if "first_round_date" in config else min(dates))
        for round_id in {match.round_id for match in matches.values()}:
            if round_id is None:
                raise InstanceDataError("round_dates_fixed requires round IDs in matches.csv")
            by_round[round_id].add(first + timedelta(hours=(round_id - 1) * interval))
    return {round_id: frozenset(allowed) for round_id, allowed in by_round.items()}


def load_instance(folder: str | Path | None = None) -> Instance:
    root = resolve_dataset_path(folder)
    teams_raw = _read_csv(root, "teams", {"team_id", "team_name", "minimum_rest_hours"})
    matches_raw = _read_csv(root, "matches", {"match_id", "team_a", "team_b"})
    venues_raw = _read_csv(root, "venues", {"venue_id", "venue_name"})
    slots_raw = _read_csv(root, "time_slots", {"slot_id", "slot_number", "start_time"})
    team_avail_raw = _read_csv(root, "team_availability", {"team_id", "date", "slot_id", "is_available"})
    venue_avail_raw = _read_csv(root, "venue_availability", {"venue_id", "date", "slot_id", "is_available"})
    pref_path = root / "preferences.csv"
    preferences_raw = _read_csv(root, "preferences", {"team_id", "preference_weight", "preferred_slot", "preferred_venue"}, allow_empty=True) if pref_path.exists() else []
    config_path = root / "config.json"
    if not config_path.is_file():
        raise InstanceDataError("Missing required source file: config.json")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise InstanceDataError(f"Invalid config.json: {exc}") from exc
    if not isinstance(config, dict):
        raise InstanceDataError("config.json must contain a JSON object")

    teams: dict[str, Team] = {}
    _unique(teams_raw, lambda row: row["team_id"].strip(), "team_id")
    for row in teams_raw:
        team_id = _identifier(row["team_id"], "teams.team_id")
        teams[team_id] = Team(team_id, _identifier(row["team_name"], f"team {team_id} name"),
                              _number(row["minimum_rest_hours"], f"team {team_id} minimum_rest_hours", 0))
    _unique(list(teams), lambda value: value, "team_id")

    matches: dict[str, Match] = {}
    _unique(matches_raw, lambda row: row["match_id"].strip(), "match_id")
    for row in matches_raw:
        match_id = _identifier(row["match_id"], "matches.match_id")
        team_a = _identifier(row["team_a"], f"match {match_id} team_a")
        team_b = _identifier(row["team_b"], f"match {match_id} team_b")
        if team_a == team_b or team_a not in teams or team_b not in teams:
            raise InstanceDataError(f"Match {match_id} must reference two distinct known teams")
        round_id = _integer(row["round"], f"match {match_id} round", 1) if row.get("round", "").strip() else None
        matches[match_id] = Match(match_id, round_id, team_a, team_b)
    _unique(list(matches), lambda value: value, "match_id")
    pairs = [(min(m.team_a, m.team_b), max(m.team_a, m.team_b)) for m in matches.values()]
    _unique(pairs, lambda value: value, "unordered team pairing")
    expected = len(teams) * (len(teams) - 1) // 2
    if len(matches) != expected:
        raise InstanceDataError(f"Single round robin requires {expected} matches, found {len(matches)}")

    venues: dict[str, Venue] = {}
    _unique(venues_raw, lambda row: row["venue_id"].strip(), "venue_id")
    for row in venues_raw:
        venue_id = _identifier(row["venue_id"], "venues.venue_id")
        venues[venue_id] = Venue(venue_id, _identifier(row["venue_name"], f"venue {venue_id} name"))
    _unique(list(venues), lambda value: value, "venue_id")

    slots: dict[str, TimeSlot] = {}
    _unique(slots_raw, lambda row: row["slot_id"].strip(), "slot_id")
    _unique(slots_raw, lambda row: row["slot_number"].strip(), "slot_number")
    for row in slots_raw:
        slot_id = _identifier(row["slot_id"], "time_slots.slot_id")
        raw_time = row["start_time"].strip()
        if not re.fullmatch(r"\d{2}:\d{2}", raw_time):
            raise InstanceDataError(f"Slot {slot_id} start_time must use HH:MM")
        try:
            start_time = time.fromisoformat(raw_time)
        except ValueError as exc:
            raise InstanceDataError(f"Slot {slot_id} has invalid start_time {raw_time!r}") from exc
        duration = _integer(row.get("duration_minutes") or config.get("match_duration_minutes", 90),
                            f"slot {slot_id} duration_minutes", 1)
        slots[slot_id] = TimeSlot(slot_id, _integer(row["slot_number"], f"slot {slot_id} slot_number", 1),
                                  start_time, duration)
    _unique(list(slots), lambda value: value, "slot_id")
    _unique([slot.slot_number for slot in slots.values()], lambda value: value, "slot_number")

    if not matches or not slots or not venues or not teams:
        raise InstanceDataError("Teams, matches, venues, and slots must be non-empty")
    dates = sorted({_parse_date(row["date"], "availability date")
                    for row in team_avail_raw + venue_avail_raw})
    if not dates:
        raise InstanceDataError("Availability files must define at least one tournament date")
    if "calendar_span_days" in config:
        span = (max(dates) - min(dates)).days + 1
        if _integer(config["calendar_span_days"], "config.calendar_span_days", 1) != span:
            raise InstanceDataError("config.calendar_span_days does not match the availability calendar")
    for field, expected_day in (("tournament_start_date", min(dates)), ("tournament_end_date", max(dates))):
        if field in config and _parse_date(str(config[field]), f"config.{field}") != expected_day:
            raise InstanceDataError(f"config.{field} does not match availability dates")
    team_availability: dict[tuple[str, date, str], bool] = {}
    for row in team_avail_raw:
        team_id, day, slot_id = row["team_id"].strip(), _parse_date(row["date"], "team availability date"), row["slot_id"].strip()
        if team_id not in teams or slot_id not in slots:
            raise InstanceDataError(f"Unknown team or slot in team_availability: {row}")
        key = (team_id, day, slot_id)
        if key in team_availability:
            raise InstanceDataError(f"Duplicate team availability key: {key}")
        team_availability[key] = _integer(row["is_available"], "is_available", 0) == 1
        if row["is_available"].strip() not in {"0", "1"}:
            raise InstanceDataError("is_available values must be 0 or 1")
    venue_availability: dict[tuple[str, date, str], bool] = {}
    for row in venue_avail_raw:
        venue_id, day, slot_id = row["venue_id"].strip(), _parse_date(row["date"], "venue availability date"), row["slot_id"].strip()
        if venue_id not in venues or slot_id not in slots:
            raise InstanceDataError(f"Unknown venue or slot in venue_availability: {row}")
        key = (venue_id, day, slot_id)
        if key in venue_availability:
            raise InstanceDataError(f"Duplicate venue availability key: {key}")
        if row["is_available"].strip() not in {"0", "1"}:
            raise InstanceDataError("is_available values must be 0 or 1")
        venue_availability[key] = row["is_available"].strip() == "1"
    expected_team_keys = {(team, day, slot) for team in teams for day in dates for slot in slots}
    expected_venue_keys = {(venue, day, slot) for venue in venues for day in dates for slot in slots}
    if set(team_availability) != expected_team_keys:
        raise InstanceDataError("team_availability must contain exactly one row per team/date/slot")
    if set(venue_availability) != expected_venue_keys:
        raise InstanceDataError("venue_availability must contain exactly one row per venue/date/slot")

    preferences: list[Preference] = []
    for row in preferences_raw:
        team_id = _identifier(row["team_id"], "preferences.team_id")
        preferred_slot = row.get("preferred_slot", "").strip() or None
        preferred_venue = row.get("preferred_venue", "").strip() or None
        weight = _number(row["preference_weight"], f"preference {team_id} weight", 0)
        if team_id not in teams:
            raise InstanceDataError(f"Unknown team in preferences: {team_id}")
        if preferred_slot is not None and preferred_slot not in slots:
            raise InstanceDataError(f"Unknown preferred slot for team {team_id}: {preferred_slot}")
        if preferred_venue is not None and preferred_venue not in venues:
            raise InstanceDataError(f"Unknown preferred venue for team {team_id}: {preferred_venue}")
        if preferred_slot is None and preferred_venue is None:
            raise InstanceDataError(f"Preference for team {team_id} names neither a slot nor venue")
        preferences.append(Preference(team_id, preferred_slot, preferred_venue, weight))

    rounds = [match.round_id for match in matches.values()]
    fixed_rounds = _check_config(config, {"num_teams": len(teams), "num_matches": len(matches),
                                         "num_venues": len(venues), "num_slots_per_day": len(slots)})
    if fixed_rounds and any(round_id is None for round_id in rounds):
        raise InstanceDataError("rounds_fixed=true requires round membership for every match")
    if fixed_rounds:
        round_teams: set[tuple[int, str]] = set()
        for match in matches.values():
            for team_id in (match.team_a, match.team_b):
                key = (int(match.round_id), team_id)
                if key in round_teams:
                    raise InstanceDataError(f"Team {team_id} appears more than once in fixed round {match.round_id}")
                round_teams.add(key)
        round_count = len({match.round_id for match in matches.values()})
        if "num_rounds" in config and _integer(config["num_rounds"], "config.num_rounds", 1) != round_count:
            raise InstanceDataError("config.num_rounds does not match the fixed match rounds")
    round_dates_fixed = config.get("round_dates_fixed", False)
    if not isinstance(round_dates_fixed, bool):
        raise InstanceDataError("config.round_dates_fixed must be true or false")
    if round_dates_fixed and not fixed_rounds:
        raise InstanceDataError("config.round_dates_fixed requires rounds_fixed=true")
    round_dates = _derive_round_dates(root, matches, config, dates) if round_dates_fixed else None
    legacy_benchmark = (len(teams) == 18 and len(matches) == 153
                        and config.get("tournament_format", "single_round_robin") == "single_round_robin")
    if preferences and "preference_evaluation" not in config and not legacy_benchmark:
        raise InstanceDataError("config.preference_evaluation must explicitly define preference-row expansion")
    preference_evaluation = str(config.get("preference_evaluation", "per_team_match"))
    if preference_evaluation != "per_team_match":
        raise InstanceDataError("config.preference_evaluation must be 'per_team_match'")
    preference_mode = str(config.get("preference_mode", "strict"))
    if preference_mode not in {"strict", "partial"}:
        raise InstanceDataError("config.preference_mode must be 'strict' or 'partial'")
    s1_mode = str(config.get("s1_mode", "jain_cv"))
    if s1_mode not in {"jain_cv", "min_rest"}:
        raise InstanceDataError("config.s1_mode must be 'jain_cv' or 'min_rest'")
    s1_target_factor = _number(config.get("s1_target_factor", 2.0), "config.s1_target_factor", 0)
    if s1_target_factor == 0:
        raise InstanceDataError("config.s1_target_factor must be greater than zero")
    return Instance(teams, matches, venues, slots, tuple(dates), team_availability,
                    venue_availability, tuple(preferences), config, fixed_rounds, preference_evaluation,
                    preference_mode, s1_mode, s1_target_factor, round_dates_fixed, round_dates)
