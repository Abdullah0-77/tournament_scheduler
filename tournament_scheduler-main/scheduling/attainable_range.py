
from __future__ import annotations

import argparse
import csv
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

from data_loader import DEFAULT_DATASET_DIR, resolve_dataset_folder

from .constraints import validate
from .instance import Instance, load_instance
from .objectives import evaluate_soft
from .schedule import InvalidCandidateError, match_interval

TERMS = ("S1", "S2", "S3")
PREFERENCE_MODES = ("strict", "partial")
S1_MODES = ("jain_cv", "min_rest")
SEEDS = (17, 29, 43)
DEFAULT_ITERATIONS = 20_000


@dataclass(frozen=True)
class SearchResult:

    value: float
    schedule: list[dict[str, Any]]
    accepted_moves: int
    feasible_proposals: int


def _copy_schedule(schedule: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [dict(row) for row in schedule]


def _move_catalog(schedule: list[dict[str, Any]], instance: Instance) -> list[tuple[int, str, tuple[str, ...]]]:
    catalog: list[tuple[int, str, tuple[str, ...]]] = []
    for index, row in enumerate(schedule):
        for field, values in (("slot_id", tuple(instance.slots)), ("venue_id", tuple(instance.venues))):
            if any(value != row[field] for value in values):
                catalog.append((index, field, values))
    return catalog


def _resource_indexes(schedule: list[dict[str, Any]], instance: Instance
                      ) -> tuple[dict[str, list[int]], dict[str, set[int]]]:
    teams: dict[str, list[int]] = defaultdict(list)
    venues: dict[str, set[int]] = defaultdict(set)
    for index, row in enumerate(schedule):
        match = instance.matches[row["match_id"]]
        teams[match.team_a].append(index)
        teams[match.team_b].append(index)
        venues[row["venue_id"]].add(index)
    return teams, venues


def _interval(row: dict[str, Any], instance: Instance,
              cache: dict[tuple[date, str], tuple[datetime, datetime]]) -> tuple[datetime, datetime]:
    raw_day = row["date"]
    if isinstance(raw_day, datetime):
        day = raw_day.date()
    else:
        day = raw_day if isinstance(raw_day, date) else date.fromisoformat(str(raw_day))
    key = (day, row["slot_id"])
    if key not in cache:
        cache[key] = match_interval(day, row["slot_id"], instance)
    return cache[key]


def preserves_hard_feasibility(current: list[dict[str, Any]], candidate: list[dict[str, Any]],
                               instance: Instance, changed_index: int, changed_field: str,
                               team_indices: dict[str, list[int]] | None = None,
                               venue_indices: dict[str, set[int]] | None = None,
                               interval_cache: dict[tuple[date, str], tuple[Any, Any]] | None = None) -> bool:
    if changed_field not in {"slot_id", "venue_id"}:
        raise ValueError("changed_field must be slot_id or venue_id")
    if team_indices is None or venue_indices is None:
        team_indices, venue_indices = _resource_indexes(current, instance)
    cache = interval_cache if interval_cache is not None else {}
    moved = candidate[changed_index]
    raw_day = moved["date"]
    day = raw_day.date() if isinstance(raw_day, datetime) else (
        raw_day if isinstance(raw_day, date) else date.fromisoformat(str(raw_day)))
    teams = instance.matches[moved["match_id"]]

    if changed_field == "slot_id":
        for team_id in (teams.team_a, teams.team_b):
            if not instance.team_availability.get((team_id, day, moved["slot_id"]), False):
                return False
    if not instance.venue_availability.get((moved["venue_id"], day, moved["slot_id"]), False):
        return False

    try:
        moved_start, moved_end = _interval(moved, instance, cache)
        if changed_field == "slot_id":
            for team_id in (teams.team_a, teams.team_b):
                team_times = []
                for other_index in team_indices.get(team_id, []):
                    if other_index == changed_index:
                        continue
                    other = current[other_index]
                    other_start, other_end = _interval(other, instance, cache)
                    if moved_start < other_end and other_start < moved_end:
                        return False
                    team_times.append((other_start, other_end, other["match_id"]))
                team_times.append((moved_start, moved_end, moved["match_id"]))
                team_times.sort(key=lambda item: (item[0], item[1], item[2]))
                minimum = instance.teams[team_id].minimum_rest_hours
                for previous, following in zip(team_times, team_times[1:]):
                    gap = (following[0] - previous[1]).total_seconds() / 3600
                    if gap < minimum:
                        return False
    except (InvalidCandidateError, TypeError, ValueError):
        return False

    for other_index in venue_indices.get(moved["venue_id"], set()):
        if other_index == changed_index:
            continue
        other_start, other_end = _interval(current[other_index], instance, cache)
        if moved_start < other_end and other_start < moved_end:
            return False
    return True


def random_move(schedule: list[dict[str, Any]], instance: Instance,
                rng: random.Random,
                catalog: list[tuple[int, str, tuple[str, ...]]] | None = None) -> list[dict[str, Any]]:
    move_options = catalog if catalog is not None else _move_catalog(schedule, instance)
    if not move_options:
        raise ValueError("No slot_id or venue_id move is possible for this schedule")
    index, field, choices = rng.choice(move_options)
    alternatives = [value for value in choices if value != schedule[index][field]]
    candidate = schedule.copy()
    candidate[index] = dict(schedule[index])
    candidate[index][field] = rng.choice(alternatives)
    return candidate


def _term_value(schedule: list[dict[str, Any]], instance: Instance, term: str,
                preference_mode: str, s1_mode: str) -> float:
    if term not in TERMS:
        raise ValueError(f"term must be one of {TERMS}")
    return evaluate_soft(schedule, instance, preference_mode, s1_mode)[term]


def search_extreme(reference: list[dict[str, Any]], instance: Instance, term: str,
                   *, direction: Literal["min", "max"], preference_mode: str,
                   s1_mode: str, seed: int, iterations: int = DEFAULT_ITERATIONS,
                   initial_temperature: float = 0.05,
                   final_temperature: float = 0.001) -> SearchResult:
    if direction not in {"min", "max"}:
        raise ValueError("direction must be 'min' or 'max'")
    if iterations < 1:
        raise ValueError("iterations must be positive")
    if initial_temperature <= 0 or final_temperature <= 0:
        raise ValueError("annealing temperatures must be positive")
    start_report = validate(reference, instance)
    if start_report["status"] != "valid" or start_report["H_total"] != 0:
        raise ValueError("starting reference schedule must be structurally valid and feasible")

    rng = random.Random(seed)
    current = _copy_schedule(reference)
    catalog = _move_catalog(current, instance)
    team_indices, venue_indices = _resource_indexes(current, instance)
    interval_cache: dict[tuple[date, str], tuple[datetime, datetime]] = {}
    current_value = _term_value(current, instance, term, preference_mode, s1_mode)
    best_value = current_value
    best_schedule = _copy_schedule(current)
    accepted = feasible = 0
    cooling = (final_temperature / initial_temperature) ** (1 / max(1, iterations - 1))
    temperature = initial_temperature

    for _ in range(iterations):
        candidate = random_move(current, instance, rng, catalog)
        changed_index = next(index for index, (before, after) in enumerate(zip(current, candidate)) if before is not after)
        changed_field = "slot_id" if current[changed_index]["slot_id"] != candidate[changed_index]["slot_id"] else "venue_id"
        if preserves_hard_feasibility(current, candidate, instance, changed_index, changed_field,
                                       team_indices, venue_indices, interval_cache):
            feasible += 1
            candidate_value = _term_value(candidate, instance, term, preference_mode, s1_mode)
            improvement = (current_value - candidate_value if direction == "min"
                           else candidate_value - current_value)
            if improvement >= 0 or rng.random() < math.exp(-abs(improvement) / temperature):
                if changed_field == "venue_id":
                    venue_indices[current[changed_index]["venue_id"]].discard(changed_index)
                    venue_indices[candidate[changed_index]["venue_id"]].add(changed_index)
                current, current_value = candidate, candidate_value
                accepted += 1
            reached = (candidate_value < best_value if direction == "min"
                       else candidate_value > best_value)
            if reached:
                best_value = candidate_value
                best_schedule = _copy_schedule(candidate)
        temperature *= cooling
    if validate(best_schedule, instance)["H_total"] != 0:
        raise AssertionError("attainable-range search returned a schedule with hard violations")
    return SearchResult(best_value, best_schedule, accepted, feasible)


def _search_key(term: str, preference_mode: str, s1_mode: str) -> tuple[str, str | None, str | None]:
    return (term, preference_mode if term == "S3" else None,
            s1_mode if term == "S1" else None)


def attainable_report(instance: Instance, reference: list[dict[str, Any]],
                      iterations: int = DEFAULT_ITERATIONS,
                      seeds: tuple[int, ...] = SEEDS) -> list[dict[str, Any]]:
    start_hard = validate(reference, instance)
    if start_hard["status"] != "valid" or start_hard["H_total"] != 0:
        raise ValueError("reference schedule must be structurally valid and feasible")
    searches: dict[tuple[str, str | None, str | None], tuple[SearchResult, SearchResult]] = {}
    report: list[dict[str, Any]] = []

    for preference_mode in PREFERENCE_MODES:
        for s1_mode in S1_MODES:
            reference_components = evaluate_soft(reference, instance, preference_mode, s1_mode)
            for term in TERMS:
                key = _search_key(term, preference_mode, s1_mode)
                if key not in searches:
                    minima = [search_extreme(reference, instance, term, direction="min",
                                             preference_mode=preference_mode, s1_mode=s1_mode,
                                             seed=seed, iterations=iterations) for seed in seeds]
                    maxima = [search_extreme(reference, instance, term, direction="max",
                                             preference_mode=preference_mode, s1_mode=s1_mode,
                                             seed=seed, iterations=iterations) for seed in seeds]
                    searches[key] = (min(minima, key=lambda result: result.value),
                                     max(maxima, key=lambda result: result.value))
                minimum, maximum = searches[key]
                best_components = evaluate_soft(minimum.schedule, instance, preference_mode, s1_mode)
                value_range = maximum.value - minimum.value
                minimum_changed = minimum.value < reference_components[term] - 1e-12
                maximum_changed = maximum.value > reference_components[term] + 1e-12
                report.append({
                    "term": term,
                    "preference_mode": preference_mode,
                    "s1_mode": s1_mode,
                    "reference": reference_components[term],
                    "best": minimum.value,
                    "worst": maximum.value,
                    "range": value_range,
                    "status": "no variation observed" if value_range <= 1e-12 else "varied",
                    "minimum_changed": minimum_changed,
                    "maximum_changed": maximum_changed,
                    "reference_components": reference_components,
                    "best_components": best_components,
                    "best_schedule": minimum.schedule,
                })
    return report


def print_report(report: list[dict[str, Any]]) -> None:
    print("Attainable soft-term ranges (best=minimizing search; worst=maximizing search):")
    print(f"{'term':<5} {'preference':<12} {'S1 mode':<10} {'reference':>11} {'best':>11} "
          f"{'worst':>11} {'range':>11} {'min search':>15} {'max search':>15}")
    print("-" * 114)
    for row in report:
        print(f"{row['term']:<5} {row['preference_mode']:<12} {row['s1_mode']:<10} "
              f"{row['reference']:>11.6f} {row['best']:>11.6f} {row['worst']:>11.6f} "
              f"{row['range']:>11.6f} {'improved' if row['minimum_changed'] else 'no improvement':>15} "
              f"{'increased' if row['maximum_changed'] else 'no increase':>15}")

    print("\nOther-term effects at each best-for-one-term schedule (positive delta = hurt):")
    print(f"{'target/mode':<31} {'other term':<11} {'reference':>11} {'at best':>11} {'delta':>11}  effect")
    print("-" * 88)
    for row in report:
        label = f"{row['term']} / {row['preference_mode']} / {row['s1_mode']}"
        for other_term in TERMS:
            if other_term == row["term"]:
                continue
            before = row["reference_components"][other_term]
            after = row["best_components"][other_term]
            delta = after - before
            effect = "hurt" if delta > 1e-12 else "improved" if delta < -1e-12 else "unchanged"
            print(f"{label:<31} {other_term:<11} {before:>11.6f} {after:>11.6f} {delta:>+11.6f}  {effect}")


def _load_reference(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if "round_id" not in row and "round" in row:
            row["round_id"] = row["round"]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_DIR),
                        help="dataset directory; relative paths use the canonical backend root, "
                             "not the current working directory")
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS,
                        help=f"proposal budget per direction and seed (default: {DEFAULT_ITERATIONS})")
    args = parser.parse_args()
    folder = resolve_dataset_folder(args.dataset)
    instance = load_instance(folder)
    reference_path = folder / "feasible_schedule.csv"
    if not reference_path.is_file():
        raise FileNotFoundError(f"Missing starting reference schedule: {reference_path}")
    report = attainable_report(instance, _load_reference(reference_path), args.iterations)
    print(f"Runs use seeds {SEEDS}, {args.iterations} proposals per direction, and change slot or venue only.")
    print_report(report)


if __name__ == "__main__":
    main()
