
from __future__ import annotations

import csv
from pathlib import Path
import random

from scheduling import load_instance, validate
from scheduling.attainable_range import (
    _load_reference,
    attainable_report,
    random_move,
    search_extreme,
    _resource_indexes,
    preserves_hard_feasibility,
)

ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = ROOT / "tournament_scheduler-main"


def _benchmark():
    instance = load_instance(BACKEND_ROOT / "dataset")
    schedule = _load_reference(BACKEND_ROOT / "dataset" / "feasible_schedule.csv")
    return instance, schedule


def test_benchmark_uses_canonical_backend_dataset_from_unrelated_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    instance, schedule = _benchmark()

    assert len(instance.teams) == 18
    assert len(schedule) == 153


def test_random_move_changes_one_slot_or_venue_and_keeps_dates():
    instance, schedule = _benchmark()
    moved = random_move(schedule, instance, random.Random(7))
    differences = []
    original_by_id = {row["match_id"]: row for row in schedule}
    moved_by_id = {row["match_id"]: row for row in moved}
    for match_id, original in original_by_id.items():
        current = moved_by_id[match_id]
        for field in set(original) | set(current):
            if original.get(field) != current.get(field):
                differences.append((match_id, field))
    assert len(differences) == 1
    assert differences[0][1] in {"slot_id", "venue_id"}
    assert all(original_by_id[key]["date"] == moved_by_id[key]["date"] for key in original_by_id)
    assert all(original_by_id[key]["round"] == moved_by_id[key]["round"] for key in original_by_id)


def test_search_extreme_returns_only_feasible_assignments():
    instance, schedule = _benchmark()
    result = search_extreme(schedule, instance, "S2", direction="min",
                            preference_mode="strict", s1_mode="jain_cv",
                            seed=7, iterations=12)
    assert validate(result.schedule, instance)["H_total"] == 0
    assert 0 <= result.value <= 1
    assert result.feasible_proposals <= 12


def test_incremental_feasibility_helper_matches_full_validator():
    instance, schedule = _benchmark()
    rng = random.Random(19)
    teams, venues = _resource_indexes(schedule, instance)
    cache = {}
    for _ in range(100):
        candidate = random_move(schedule, instance, rng)
        changed_index = next(index for index, (before, after) in enumerate(zip(schedule, candidate))
                             if before is not after)
        changed_field = ("slot_id" if schedule[changed_index]["slot_id"] != candidate[changed_index]["slot_id"]
                         else "venue_id")
        incremental = preserves_hard_feasibility(schedule, candidate, instance, changed_index,
                                                 changed_field, teams, venues, cache)
        full = validate(candidate, instance)
        assert incremental == (full["status"] == "valid" and full["H_total"] == 0)


def test_attainable_report_emits_all_terms_modes_and_tradeoffs():
    instance, schedule = _benchmark()
    report = attainable_report(instance, schedule, iterations=1, seeds=(7,))
    assert len(report) == 12
    assert {row["term"] for row in report} == {"S1", "S2", "S3"}
    assert {row["preference_mode"] for row in report} == {"strict", "partial"}
    assert {row["s1_mode"] for row in report} == {"jain_cv", "min_rest"}
    for row in report:
        assert row["best"] <= row["reference"] + 1e-12
        assert row["worst"] >= row["reference"] - 1e-12
        assert row["range"] >= 0
        assert isinstance(row["minimum_changed"], bool)
        assert isinstance(row["maximum_changed"], bool)
        assert set(row["best_components"]) == {"S1", "S2", "S3"}
