
from __future__ import annotations

import math
import statistics
from collections import Counter
from typing import Iterable, Mapping

from .instance import Instance
from .schedule import InvalidCandidateError, ScheduledMatch, group_schedule, normalize_schedule


def _clip(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("soft objective produced a non-finite value")
    return min(1.0, max(0.0, value))


def s1_rest_fairness(rows: list[ScheduledMatch], instance: Instance, s1_mode: str | None = None,
                     s1_target_factor: float | None = None) -> float:
    return _s1_grouped(group_schedule(rows)[0], instance, s1_mode, s1_target_factor)


def _s1_grouped(grouped: dict[str, list[ScheduledMatch]], instance: Instance,
                s1_mode: str | None = None, s1_target_factor: float | None = None) -> float:
    mode = s1_mode or instance.s1_mode
    target_factor = instance.s1_target_factor if s1_target_factor is None else float(s1_target_factor)
    if mode not in {"jain_cv", "min_rest"}:
        raise ValueError("s1_mode must be 'jain_cv' or 'min_rest'")
    if not math.isfinite(target_factor) or target_factor <= 0:
        raise ValueError("s1_target_factor must be finite and greater than zero")
    if mode == "min_rest":


        scores: list[float] = []
        for team_id in instance.teams:
            items = grouped.get(team_id, [])
            if len(items) < 2:
                scores.append(0.0)
                continue
            gaps = [max(0.0, (right.start - left.end).total_seconds() / 3600)
                    for left, right in zip(items, items[1:])]
            reference = instance.teams[team_id].minimum_rest_hours * target_factor
            scores.append(0.0 if reference <= 0 else _clip(1.0 - min(gaps) / reference))
        return _clip(statistics.fmean(scores)) if scores else 0.0

    within_values: list[float] = []
    means: list[float] = []
    for team_id in instance.teams:
        items = grouped.get(team_id, [])
        gaps = [max(0.0, (right.start - left.end).total_seconds() / 3600)
                for left, right in zip(items, items[1:])]
        if len(items) < 2:
            within = 0.0
        else:
            mean_gap = statistics.fmean(gaps)
            if mean_gap == 0:
                within = 0.0 if all(gap == 0 for gap in gaps) else 1.0
            else:
                within = min(1.0, statistics.pstdev(gaps) / mean_gap)
        within_values.append(within)
        means.append(statistics.fmean(gaps) if gaps else 0.0)
    sum_means = math.fsum(means)
    square_sum = math.fsum(value * value for value in means)
    jain = 1.0 if square_sum == 0 else _clip(sum_means * sum_means / (len(means) * square_sum))
    return _clip(0.5 * statistics.fmean(within_values) + 0.5 * (1.0 - jain))


def s2_slot_balance(rows: list[ScheduledMatch], instance: Instance) -> float:
    return _s2_grouped(group_schedule(rows)[0], instance)


def _s2_grouped(grouped: dict[str, list[ScheduledMatch]], instance: Instance) -> float:
    slot_count = len(instance.slots)
    if slot_count == 1:
        return 0.0
    values: list[float] = []
    for team_id, items in grouped.items():
        match_count = len(items)
        counts = Counter(row.slot_id for row in items)
        numerator = math.fsum(abs(counts[slot_id] - match_count / slot_count)
                              for slot_id in instance.slots)
        denominator = 2 * match_count * (1 - 1 / slot_count)
        values.append(numerator / denominator)
    return _clip(statistics.fmean(values)) if values else 0.0


def s3_preference_satisfaction(rows: list[ScheduledMatch], instance: Instance,
                               preference_mode: str | None = None) -> float:
    return _s3_grouped(group_schedule(rows)[0], instance, preference_mode)


def _s3_grouped(grouped: dict[str, list[ScheduledMatch]], instance: Instance,
                preference_mode: str | None = None) -> float:
    mode = preference_mode or instance.preference_mode
    if mode not in {"strict", "partial"}:
        raise ValueError("preference_mode must be 'strict' or 'partial'")
    if not instance.preferences:
        return 0.0
    weighted_total = unmet_total = 0.0
    for preference in instance.preferences:
        if preference.weight == 0:
            continue
        for row in grouped.get(preference.team_id, []):
            weighted_total += preference.weight
            slot_named = preference.preferred_slot is not None
            venue_named = preference.preferred_venue is not None
            slot_matches = not slot_named or row.slot_id == preference.preferred_slot
            venue_matches = not venue_named or row.venue_id == preference.preferred_venue
            if mode == "strict":
                satisfied_credit = float(slot_matches and venue_matches)
            elif slot_named and venue_named:
                satisfied_credit = 0.5 * float(slot_matches) + 0.5 * float(venue_matches)
            else:
                satisfied_credit = float(slot_matches and venue_matches)
            unmet_total += preference.weight * (1.0 - satisfied_credit)
    if weighted_total == 0:
        return 0.0
    return _clip(unmet_total / weighted_total)


def evaluate_soft(schedule: Iterable[Mapping[str, object]], instance: Instance,
                  preference_mode: str | None = None, s1_mode: str | None = None,
                  s1_target_factor: float | None = None) -> dict[str, float]:
    try:
        rows = normalize_schedule(schedule, instance)
    except (InvalidCandidateError, TypeError, ValueError) as exc:
        raise InvalidCandidateError(str(exc)) from exc
    return evaluate_soft_normalized(rows, instance, preference_mode, s1_mode, s1_target_factor)


def evaluate_soft_normalized(rows: list[ScheduledMatch], instance: Instance,
                             preference_mode: str | None = None, s1_mode: str | None = None,
                             s1_target_factor: float | None = None) -> dict[str, float]:
    grouped = group_schedule(rows)[0]
    return evaluate_soft_grouped(grouped, instance, preference_mode, s1_mode, s1_target_factor)


def evaluate_soft_grouped(grouped: dict[str, list[ScheduledMatch]], instance: Instance,
                          preference_mode: str | None = None, s1_mode: str | None = None,
                          s1_target_factor: float | None = None) -> dict[str, float]:
    return {"S1": _s1_grouped(grouped, instance, s1_mode, s1_target_factor),
            "S2": _s2_grouped(grouped, instance),
            "S3": _s3_grouped(grouped, instance, preference_mode)}
