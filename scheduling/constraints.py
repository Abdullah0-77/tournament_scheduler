
from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Mapping

from .instance import Instance
from .schedule import InvalidCandidateError, ScheduledMatch, group_schedule, normalize_schedule


def _overlap_pairs(ordered: list[ScheduledMatch]) -> int:
    count = 0
    for index, current in enumerate(ordered):
        following = index + 1
        while following < len(ordered) and ordered[following].start < current.end:
            count += 1
            following += 1
    return count


def _invalid_result(error: str) -> dict[str, Any]:
    return {"feasible": False, "status": "invalid_candidate", "H1": None, "H2": None,
            "H3": None, "H4": None, "H5": None, "H6": None, "H_total": None,
            "H6_shortfall_hours": None, "errors": [error]}


def validate_normalized(rows: list[ScheduledMatch], instance: Instance,
                        grouped: tuple[dict[str, list[ScheduledMatch]], dict[str, list[ScheduledMatch]]] | None = None) -> dict[str, Any]:
    occurrences = Counter(row.match_id for row in rows)
    h1 = sum(abs(occurrences[match_id] - 1) for match_id in instance.matches)

    team_rows, venue_rows = grouped if grouped is not None else group_schedule(rows)
    h4 = h5 = 0
    for row in rows:
        for team_id in (row.team_a, row.team_b):
            if not instance.team_availability.get((team_id, row.date, row.slot_id), False):
                h4 += 1
        if not instance.venue_availability.get((row.venue_id, row.date, row.slot_id), False):
            h5 += 1

    h2 = sum(_overlap_pairs(items) for items in team_rows.values())
    h3 = sum(_overlap_pairs(items) for items in venue_rows.values())
    h6 = 0
    shortfall = 0.0
    for team_id, ordered in team_rows.items():
        minimum = instance.teams[team_id].minimum_rest_hours
        for previous, following in zip(ordered, ordered[1:]):
            gap = (following.start - previous.end).total_seconds() / 3600
            if gap < minimum:
                h6 += 1
                shortfall += minimum - gap

    total = h1 + h2 + h3 + h4 + h5 + h6
    errors = [f"H{i} has {value} violation(s)" for i, value in
              enumerate((h1, h2, h3, h4, h5, h6), start=1) if value]
    return {"feasible": total == 0, "status": "valid", "H1": h1, "H2": h2, "H3": h3,
            "H4": h4, "H5": h5, "H6": h6, "H_total": total,
            "H6_shortfall_hours": round(shortfall, 10), "errors": errors}


def validate(schedule: Iterable[Mapping[str, Any]], instance: Instance) -> dict[str, Any]:
    try:
        rows = normalize_schedule(schedule, instance)
        return validate_normalized(rows, instance)
    except (InvalidCandidateError, TypeError, ValueError) as exc:
        return _invalid_result(str(exc))
