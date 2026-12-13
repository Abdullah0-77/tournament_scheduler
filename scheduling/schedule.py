
from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Iterable, Mapping
from zoneinfo import ZoneInfo

from .instance import Instance, Match


class InvalidCandidateError(ValueError):
    pass


@dataclass(frozen=True)
class ScheduledMatch:

    match_id: str
    round_id: int | None
    date: date
    slot_id: str
    venue_id: str
    team_a: str
    team_b: str
    start: datetime
    end: datetime


def _parse_candidate_date(value: Any, label: str) -> date:
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            raise InvalidCandidateError(f"{label} must be a date without a timezone")
        value = value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        raise InvalidCandidateError(f"{label} must use YYYY-MM-DD")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise InvalidCandidateError(f"{label} must use YYYY-MM-DD: {value!r}") from exc
    if parsed.isoformat() != value:
        raise InvalidCandidateError(f"{label} must use YYYY-MM-DD: {value!r}")
    return parsed


def _configured_start(day: date, start_time: time, instance: Instance) -> datetime:
    naive = datetime.combine(day, start_time)
    zone_name = instance.config.get("timezone")
    if zone_name is None:
        return naive
    zone = ZoneInfo(str(zone_name))
    first = naive.replace(tzinfo=zone, fold=0)
    second = naive.replace(tzinfo=zone, fold=1)
    if first.utcoffset() != second.utcoffset():
        raise InvalidCandidateError(f"Ambiguous local timestamp in configured timezone: {naive}")
    round_trip = first.astimezone(timezone.utc).astimezone(zone).replace(tzinfo=None)
    if round_trip != naive:
        raise InvalidCandidateError(f"Nonexistent local timestamp in configured timezone: {naive}")
    return first


def match_interval(day: date, slot_id: str, instance: Instance) -> tuple[datetime, datetime]:
    slot = instance.slots.get(slot_id)
    if slot is None:
        raise InvalidCandidateError(f"Unknown slot_id: {slot_id!r}")
    start = _configured_start(day, slot.start_time, instance)
    if start.tzinfo is not None:
        start = start.astimezone(timezone.utc)
    return start, start + timedelta(minutes=slot.duration_minutes)


def normalize_schedule(schedule: Iterable[Mapping[str, Any]], instance: Instance) -> list[ScheduledMatch]:
    if schedule is None or isinstance(schedule, (str, bytes, Mapping)):
        raise InvalidCandidateError("schedule must be an iterable of assignment records")
    normalized: list[ScheduledMatch] = []
    required = {"match_id", "date", "slot_id", "venue_id"}
    try:
        rows = list(schedule)
    except TypeError as exc:
        raise InvalidCandidateError("schedule must be an iterable of assignment records") from exc
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise InvalidCandidateError(f"schedule row {index} must be a mapping")
        missing = required - set(row)
        if missing:
            raise InvalidCandidateError(f"schedule row {index} missing fields: {sorted(missing)}")
        match_id = row["match_id"]
        if not isinstance(match_id, str) or match_id not in instance.matches:
            raise InvalidCandidateError(f"schedule row {index} has unknown match_id: {match_id!r}")
        match: Match = instance.matches[match_id]
        slot_id, venue_id = row["slot_id"], row["venue_id"]
        if not isinstance(slot_id, str) or slot_id not in instance.slots:
            raise InvalidCandidateError(f"schedule row {index} has unknown slot_id: {slot_id!r}")
        if not isinstance(venue_id, str) or venue_id not in instance.venues:
            raise InvalidCandidateError(f"schedule row {index} has unknown venue_id: {venue_id!r}")
        day = _parse_candidate_date(row["date"], f"schedule row {index} date")
        raw_round = row.get("round_id", row.get("round"))
        round_id: int | None = None
        if raw_round is not None:
            if isinstance(raw_round, bool):
                raise InvalidCandidateError(f"schedule row {index} round_id must be an integer")
            try:
                round_id = int(raw_round)
            except (TypeError, ValueError) as exc:
                raise InvalidCandidateError(f"schedule row {index} round_id must be an integer") from exc
            if str(round_id) != str(raw_round).strip():
                raise InvalidCandidateError(f"schedule row {index} round_id must be an integer")
        if instance.fixed_rounds and round_id is None:
            raise InvalidCandidateError(f"schedule row {index} requires round_id for fixed-round instance")
        if instance.fixed_rounds and round_id != match.round_id:
            raise InvalidCandidateError(
                f"schedule row {index} assigns {match_id} to round {round_id}, expected {match.round_id}"
            )
        if instance.round_dates_fixed:
            allowed_dates = (instance.round_dates or {}).get(round_id, frozenset())
            if day not in allowed_dates:
                allowed = ", ".join(sorted(value.isoformat() for value in allowed_dates)) or "none"
                raise InvalidCandidateError(
                    f"schedule row {index} date {day.isoformat()} is not allowed for round {round_id}; expected {allowed}"
                )
        for team_key, expected in (("team_a", match.team_a), ("team_b", match.team_b)):
            if team_key in row and row[team_key] != expected:
                raise InvalidCandidateError(f"schedule row {index} {team_key} disagrees with matches.csv")
        start, end = match_interval(day, slot_id, instance)
        normalized.append(ScheduledMatch(match_id, round_id, day, slot_id, venue_id,
                                         match.team_a, match.team_b, start, end))
    return normalized


def group_schedule(rows: list[ScheduledMatch]) -> tuple[dict[str, list[ScheduledMatch]], dict[str, list[ScheduledMatch]]]:
    teams: dict[str, list[ScheduledMatch]] = defaultdict(list)
    venues: dict[str, list[ScheduledMatch]] = defaultdict(list)
    for row in rows:
        teams[row.team_a].append(row)
        teams[row.team_b].append(row)
        venues[row.venue_id].append(row)
    key = lambda row: (row.start, row.end, row.match_id)
    return ({team: sorted(items, key=key) for team, items in teams.items()},
            {venue: sorted(items, key=key) for venue, items in venues.items()})
