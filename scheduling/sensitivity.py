
from __future__ import annotations

import argparse
import random
import statistics
from typing import Any

from data_loader import DEFAULT_DATASET_DIR, resolve_dataset_folder

from .constraints import validate
from .fitness import DEFAULT_WEIGHTS
from .instance import Instance, load_instance
from .objectives import evaluate_soft


def _signature(schedule: list[dict[str, Any]]) -> tuple[tuple[str, str, str], ...]:
    return tuple(sorted((str(row["match_id"]), str(row["slot_id"]), str(row["venue_id"]))
                        for row in schedule))


def random_feasible_schedules(instance: Instance, reference: list[dict[str, Any]],
                              count: int = 100, seed: int = 42) -> list[list[dict[str, Any]]]:
    if count < 1:
        return []
    if not validate(reference, instance)["feasible"]:
        raise ValueError("reference schedule must be feasible before sensitivity sampling")
    rng = random.Random(seed)
    current = [dict(row) for row in reference]
    signatures = {_signature(current)}
    samples: list[list[dict[str, Any]]] = []
    max_attempts = max(count * 500, len(current) * 100)
    attempts = 0
    while len(samples) < count and attempts < max_attempts:
        attempts += 1
        index = rng.randrange(len(current))
        original = current[index]
        alternatives = [(slot_id, venue_id) for slot_id in instance.slots for venue_id in instance.venues
                        if (slot_id, venue_id) != (original["slot_id"], original["venue_id"])]
        rng.shuffle(alternatives)
        accepted: list[dict[str, Any]] | None = None
        for slot_id, venue_id in alternatives:
            trial = [dict(row) for row in current]
            trial[index]["slot_id"] = slot_id
            trial[index]["venue_id"] = venue_id
            if validate(trial, instance)["feasible"]:
                accepted = trial
                break
        if accepted is None:
            continue
        current = accepted
        signature = _signature(current)
        if signature not in signatures:
            signatures.add(signature)
            samples.append([dict(row) for row in current])
    if len(samples) < count:
        raise RuntimeError(f"Generated {len(samples)} unique feasible schedules; requested {count}")
    return samples


def sensitivity_report(instance: Instance, reference: list[dict[str, Any]],
                       count: int = 100, seed: int = 42) -> dict[str, dict[str, dict[str, float]]]:
    schedules = [reference, *random_feasible_schedules(instance, reference, count, seed)]
    report: dict[str, dict[str, dict[str, float]]] = {}
    for preference_mode in ("strict", "partial"):
        for s1_mode in ("jain_cv", "min_rest"):
            label = f"{preference_mode}/{s1_mode}"
            values = {key: [evaluate_soft(schedule, instance, preference_mode, s1_mode)[key]
                            for schedule in schedules] for key in ("S1", "S2", "S3")}
            report[label] = {
                key: {"min": min(items), "max": max(items), "std": statistics.pstdev(items),
                      "weighted_std": DEFAULT_WEIGHTS[key] * statistics.pstdev(items)}
                for key, items in values.items()
            }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_DIR),
                        help="dataset directory; relative paths use the canonical backend root, "
                             "not the current working directory")
    parser.add_argument("--count", type=int, default=100, help="number of random feasible schedules")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    folder = resolve_dataset_folder(args.dataset)
    instance = load_instance(folder)
    reference_path = folder / "feasible_schedule.csv"
    if not reference_path.is_file():
        raise FileNotFoundError(f"Missing benchmark schedule: {reference_path}")
    import csv
    with reference_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reference = list(csv.DictReader(stream))
    for row in reference:
        row["round_id"] = row.pop("round")
    report = sensitivity_report(instance, reference, args.count, args.seed)
    print(f"Sensitivity across {args.count + 1} feasible schedules (weighted contribution std uses default weights):")
    print(f"{'preference/S1 mode':<22} {'term':<5} {'min':>10} {'max':>10} {'std':>10} {'weighted std':>14}")
    print("-" * 75)
    for mode, components in report.items():
        for component, values in components.items():
            print(f"{mode:<22} {component:<5} {values['min']:>10.6f} {values['max']:>10.6f} "
                  f"{values['std']:>10.6f} {values['weighted_std']:>14.6f}")


if __name__ == "__main__":
    main()
