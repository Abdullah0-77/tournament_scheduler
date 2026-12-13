
from __future__ import annotations

import csv
import itertools
import json
import math
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from scheduling import InstanceDataError, fitness, load_instance, validate
from scheduling.objectives import evaluate_soft, s2_slot_balance, s3_preference_satisfaction
from scheduling.fitness import normalize_weights
from dataset_generator import generate_instance
from data_loader import load_dataset
from greedy_baseline import generate_greedy_schedule
from problem_model import build_problem

ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = ROOT / "tournament_scheduler-main"
DATASET_DIR = BACKEND_ROOT / "dataset"


def benchmark_instance():
    return load_instance(DATASET_DIR)


def test_legacy_benchmark_config_uses_timezone_free_and_preference_defaults(tmp_path):
    folder = tmp_path / "dataset"
    shutil.copytree(DATASET_DIR, folder)
    config_path = folder / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.pop("timezone", None)
    config.pop("preference_evaluation", None)
    config_path.write_text(json.dumps(config), encoding="utf-8")

    instance = load_instance(folder)

    assert instance.config.get("timezone") is None
    assert instance.preference_evaluation == "per_team_match"


def reference_schedule():
    with (DATASET_DIR / "feasible_schedule.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["round_id"] = row.pop("round")
    return rows


def test_benchmark_helpers_use_canonical_backend_dataset_from_unrelated_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    instance = benchmark_instance()
    schedule = reference_schedule()

    assert len(instance.teams) == 18
    assert len(schedule) == 153


def tiny_instance(folder: Path, *, slot_specs=None, preference_rows=None, dates=None):
    folder.mkdir(parents=True, exist_ok=True)
    dates = dates or ["2027-01-01", "2027-01-03", "2027-01-05"]
    slot_specs = slot_specs or [("S1", 1, "08:00", 90), ("S2", 2, "11:00", 90)]
    teams = ["A", "B", "C", "D"]
    venues = ["V1", "V2"]
    pairs = list(itertools.combinations(teams, 2))
    matches = [(f"M{i + 1}", a, b) for i, (a, b) in enumerate(pairs)]
    _write_csv(folder / "teams.csv", ["team_id", "team_name", "minimum_rest_hours"],
               [[team, team, 24] for team in teams])
    _write_csv(folder / "matches.csv", ["match_id", "team_a", "team_b"], matches)
    _write_csv(folder / "venues.csv", ["venue_id", "venue_name"], [[v, v] for v in venues])
    _write_csv(folder / "time_slots.csv", ["slot_id", "slot_number", "start_time", "duration_minutes"], slot_specs)
    _write_csv(folder / "team_availability.csv", ["team_id", "date", "slot_id", "is_available"],
               [[team, day, slot[0], 1] for team in teams for day in dates for slot in slot_specs])
    _write_csv(folder / "venue_availability.csv", ["venue_id", "date", "slot_id", "is_available"],
               [[venue, day, slot[0], 1] for venue in venues for day in dates for slot in slot_specs])
    if preference_rows is not None:
        _write_csv(folder / "preferences.csv", ["team_id", "preferred_slot", "preferred_venue", "preference_weight"], preference_rows)
    config = {"tournament_format": "single_round_robin", "num_teams": 4, "num_matches": 6,
              "num_venues": 2, "num_slots_per_day": len(slot_specs), "match_duration_minutes": 90,
              "rounds_fixed": False, "preference_evaluation": "per_team_match", "timezone": None}
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return load_instance(folder)


def _write_csv(path: Path, headers: list[str], rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


def tiny_full_schedule(instance, *, venues_by_match=None):
    venues_by_match = venues_by_match or {"M1": "V1", "M2": "V1", "M3": "V2",
                                         "M4": "V2", "M5": "V1", "M6": "V2"}
    days = {"M1": "2027-01-01", "M6": "2027-01-01",
            "M2": "2027-01-03", "M5": "2027-01-03",
            "M3": "2027-01-05", "M4": "2027-01-05"}
    return [{"match_id": match_id, "date": days[match_id], "slot_id": "S1",
             "venue_id": venues_by_match[match_id]} for match_id in instance.matches]


def test_reference_schedule_has_no_hard_violations():
    result = validate(reference_schedule(), benchmark_instance())
    assert result["H_total"] == 0
    assert [result[f"H{i}"] for i in range(1, 7)] == [0] * 6


def test_one_missing_fixture_adds_one_h1():
    result = validate(reference_schedule()[1:], benchmark_instance())
    assert result["H1"] == 1


def test_one_duplicate_fixture_adds_one_h1():
    schedule = reference_schedule()
    schedule.append(dict(schedule[0]))
    assert validate(schedule, benchmark_instance())["H1"] == 1


def test_overlapping_matches_for_one_team_add_one_h2():
    instance = benchmark_instance()
    matches = list(instance.matches.values())
    first = matches[0]
    second = next(match for match in matches[1:] if first.team_a in (match.team_a, match.team_b)
                  or first.team_b in (match.team_a, match.team_b))
    schedule = [{"match_id": first.match_id, "round_id": first.round_id, "date": "2027-01-01", "slot_id": "S1", "venue_id": "V01"},
                {"match_id": second.match_id, "round_id": second.round_id, "date": "2027-01-01", "slot_id": "S1", "venue_id": "V02"}]
    assert validate(schedule, instance)["H2"] == 1


def test_overlapping_matches_at_one_venue_add_one_h3():
    instance = benchmark_instance()
    matches = list(instance.matches.values())
    first = matches[0]
    second = next(match for match in matches[1:] if not {first.team_a, first.team_b}.intersection({match.team_a, match.team_b}))
    schedule = [{"match_id": match.match_id, "round_id": match.round_id, "date": "2027-01-01", "slot_id": "S1", "venue_id": "V01"}
                for match in (first, second)]
    assert validate(schedule, instance)["H3"] == 1


def test_unavailable_team_assignment_adds_one_h4(tmp_path):
    instance = tiny_instance(tmp_path / "data")
    availability = dict(instance.team_availability)
    availability[("A", instance.dates[0], "S1")] = False
    instance = replace(instance, team_availability=availability)
    row = {"match_id": "M1", "date": instance.dates[0].isoformat(), "slot_id": "S1", "venue_id": "V1"}
    assert validate([row], instance)["H4"] == 1


def test_unavailable_venue_assignment_adds_one_h5(tmp_path):
    instance = tiny_instance(tmp_path / "data")
    availability = dict(instance.venue_availability)
    availability[("V1", instance.dates[0], "S1")] = False
    instance = replace(instance, venue_availability=availability)
    row = {"match_id": "M1", "date": instance.dates[0].isoformat(), "slot_id": "S1", "venue_id": "V1"}
    assert validate([row], instance)["H5"] == 1


@pytest.mark.parametrize(("slot_specs", "first_slot", "second_day", "second_slot", "expected"), [
    ([ ("S1", 1, "08:00", 90), ("S2", 2, "08:30", 90) ], "S1", "2027-01-02", "S2", 1),
    ([ ("S1", 1, "08:00", 90), ("S2", 2, "21:30", 90) ], "S1", "2027-01-01", "S2", 12),
])
def test_h6_count_and_shortfall_diagnostics(tmp_path, slot_specs, first_slot, second_day, second_slot, expected):
    instance = tiny_instance(tmp_path / "data", slot_specs=slot_specs,
                             dates=["2027-01-01", "2027-01-02", "2027-01-03"])
    schedule = [{"match_id": "M1", "date": "2027-01-01", "slot_id": first_slot, "venue_id": "V1"},
                {"match_id": "M2", "date": second_day, "slot_id": second_slot, "venue_id": "V2"}]
    result = validate(schedule, instance)
    assert result["H6"] == 1
    assert result["H6_shortfall_hours"] == pytest.approx(expected)


def test_different_slot_ids_still_detect_timestamp_overlap(tmp_path):
    instance = tiny_instance(tmp_path / "data", slot_specs=[("S1", 1, "08:00", 90),
                                                              ("S2", 2, "08:30", 90)])
    schedule = [{"match_id": "M1", "date": "2027-01-01", "slot_id": "S1", "venue_id": "V1"},
                {"match_id": "M2", "date": "2027-01-01", "slot_id": "S2", "venue_id": "V1"}]
    result = validate(schedule, instance)
    assert result["H2"] == 1
    assert result["H3"] == 1


def test_half_open_intervals_do_not_overlap_at_equal_end_start(tmp_path):
    instance = tiny_instance(tmp_path / "data", slot_specs=[("S1", 1, "08:00", 90),
                                                              ("S2", 2, "09:30", 90)])
    schedule = [{"match_id": "M1", "date": "2027-01-01", "slot_id": "S1", "venue_id": "V1"},
                {"match_id": "M2", "date": "2027-01-01", "slot_id": "S2", "venue_id": "V1"}]
    result = validate(schedule, instance)
    assert result["H2"] == 0
    assert result["H3"] == 0


def test_empty_preferences_return_zero_without_division(tmp_path):
    instance = tiny_instance(tmp_path / "data")
    result = evaluate_soft(tiny_full_schedule(instance), instance)
    assert result["S3"] == 0


def test_zero_preference_weights_are_ignored(tmp_path):
    instance = tiny_instance(tmp_path / "data", preference_rows=[["A", "S2", "V1", 0]])
    assert s3_preference_satisfaction([], instance) == 0


def test_zero_mean_rest_and_zero_gaps_keep_s1_finite(tmp_path):
    instance = tiny_instance(tmp_path / "data")
    rows = [{"match_id": "M1", "date": "2027-01-01", "slot_id": "S1", "venue_id": "V1"},
            {"match_id": "M2", "date": "2027-01-01", "slot_id": "S1", "venue_id": "V2"}]
    result = evaluate_soft(rows, instance)
    assert math.isfinite(result["S1"])
    assert 0 <= result["S1"] <= 1


def test_teams_with_fewer_than_two_matches_have_zero_within_term(tmp_path):
    instance = tiny_instance(tmp_path / "data")
    rows = [{"match_id": "M1", "date": "2027-01-01", "slot_id": "S1", "venue_id": "V1"}]
    assert evaluate_soft(rows, instance)["S1"] == pytest.approx(0.0)


def test_s2_is_zero_with_one_slot(tmp_path):
    instance = tiny_instance(tmp_path / "data", slot_specs=[("S1", 1, "08:00", 90)])
    rows = tiny_full_schedule(instance)
    assert s2_slot_balance([], instance) == 0
    assert evaluate_soft(rows, instance)["S2"] == 0


def test_invalid_candidate_returns_status_and_no_soft_penalty():
    instance = benchmark_instance()
    result = fitness([{"match_id": "M001"}], instance)
    assert result["status"] == "invalid_candidate"
    assert result["soft_penalty"] is None
    assert result["fitness"] is None
    assert "missing fields" in result["errors"][0]


def test_unknown_candidate_id_is_not_counted_as_h1():
    instance = benchmark_instance()
    result = validate([{"match_id": "unknown", "date": "2027-01-01", "slot_id": "S1", "venue_id": "V01", "round_id": 1}], instance)
    assert result["status"] == "invalid_candidate"
    assert result["H_total"] is None


def test_fixed_round_mismatch_is_invalid_candidate():
    row = dict(reference_schedule()[0])
    row["round_id"] = "2"
    assert validate([row], benchmark_instance())["status"] == "invalid_candidate"


def _copy_benchmark_with_round_dates(tmp_path: Path, enabled: bool, *, without_reference: bool = False) -> Path:
    target = tmp_path / "benchmark"
    shutil.copytree(DATASET_DIR, target)
    config_path = target / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["round_dates_fixed"] = enabled
    config_path.write_text(json.dumps(config), encoding="utf-8")
    if without_reference:
        (target / "feasible_schedule.csv").unlink()
    return target


def test_wrong_round_date_is_invalid_when_round_dates_are_fixed(tmp_path):
    instance = load_instance(_copy_benchmark_with_round_dates(tmp_path, True))
    row = dict(reference_schedule()[0])
    row["date"] = "2027-01-02"
    result = validate([row], instance)
    assert result["status"] == "invalid_candidate"
    assert "not allowed for round" in result["errors"][0]


def test_wrong_round_date_is_allowed_by_default(tmp_path):
    instance = load_instance(_copy_benchmark_with_round_dates(tmp_path, False))
    row = dict(reference_schedule()[0])
    row["date"] = "2027-01-02"
    result = validate([row], instance)
    assert not instance.round_dates_fixed
    assert result["status"] == "valid"


def test_round_dates_fall_back_to_first_date_and_interval(tmp_path):
    folder = _copy_benchmark_with_round_dates(tmp_path, True, without_reference=True)
    config_path = folder / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["first_round_date"] = "2027-01-01"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    instance = load_instance(folder)
    row = dict(reference_schedule()[0])
    row["date"] = "2027-01-03"
    assert validate([row], instance)["status"] == "invalid_candidate"


def test_fixed_benchmark_dates_keep_minimum_rest_above_24_hours(tmp_path):
    from scheduling.schedule import normalize_schedule

    instance = load_instance(_copy_benchmark_with_round_dates(tmp_path, True))
    first_match = next(match for match in instance.matches.values() if match.round_id == 1)
    second_match = next(match for match in instance.matches.values() if match.round_id == 2
                        and {first_match.team_a, first_match.team_b}.intersection({match.team_a, match.team_b}))
    reference = {row["match_id"]: row for row in reference_schedule()}
    first = dict(reference[first_match.match_id])
    second = dict(reference[second_match.match_id])
    first["slot_id"] = "S4"
    second["slot_id"] = "S1"
    result = validate([first, second], instance)
    intervals = sorted(normalize_schedule([first, second], instance), key=lambda row: row.start)
    gap = (intervals[1].start - intervals[0].end).total_seconds() / 3600
    assert gap == pytest.approx(37.5)
    assert result["H2"] == 0
    assert result["H6"] == 0


def test_generated_rounds_allow_h2_and_h6_when_dates_are_not_fixed(tmp_path):
    folder = tmp_path / "generated"
    generate_instance(folder, num_teams=8, num_venues=4, num_slots=4,
                      num_days=15, start_date="2028-02-01")
    instance = load_instance(folder)
    matches = list(instance.matches.values())
    first = matches[0]
    second = next(match for match in matches[1:] if {first.team_a, first.team_b}.intersection(
        {match.team_a, match.team_b}))
    schedule = [
        {"match_id": match.match_id, "round_id": match.round_id, "date": "2028-02-01",
         "slot_id": "S1", "venue_id": f"V{index + 1:02d}"}
        for index, match in enumerate((first, second))
    ]
    result = validate(schedule, instance)
    assert not instance.round_dates_fixed
    assert result["status"] == "valid"
    assert result["H2"] == 1
    assert result["H6"] == 1


def test_s1_s2_s3_remain_bounded_for_feasible_and_broken_schedules():
    instance = benchmark_instance()
    schedules = [reference_schedule(), reference_schedule()[:4]]
    broken = [dict(row) for row in reference_schedule()[:4]]
    broken[0]["date"] = "2027-01-01"
    broken[0]["slot_id"] = "S4"
    broken[0]["venue_id"] = "V06"
    schedules.append(broken)
    for schedule in schedules:
        components = evaluate_soft(schedule, instance)
        assert all(math.isfinite(value) and 0 <= value <= 1 for value in components.values())


def test_fitness_dominates_hard_violations():
    instance = benchmark_instance()
    feasible = fitness(reference_schedule(), instance)
    broken = fitness(reference_schedule()[:-1], instance)
    assert feasible["feasible"] and feasible["fitness"] <= 1
    assert not broken["feasible"] and broken["fitness"] >= 100


def test_fixing_one_violation_never_increases_fitness():
    instance = benchmark_instance()
    feasible_schedule = reference_schedule()
    broken = [*feasible_schedule, dict(feasible_schedule[0])]
    assert fitness(feasible_schedule, instance)["fitness"] <= fitness(broken, instance)["fitness"]


def test_hand_computed_four_team_soft_scores(tmp_path):
    instance = tiny_instance(tmp_path / "data", preference_rows=[["A", "S1", "V1", 1]])
    schedule = tiny_full_schedule(instance)
    components = evaluate_soft(schedule, instance)
    assert components["S1"] == pytest.approx(0.0)
    assert components["S2"] == pytest.approx(1.0)
    assert components["S3"] == pytest.approx(1 / 3)


def test_partial_preference_mode_credits_each_named_field(tmp_path):
    instance = tiny_instance(tmp_path / "data", preference_rows=[["A", "S1", "V1", 1]])
    schedule = tiny_full_schedule(instance)
    default_s3 = evaluate_soft(schedule, instance)["S3"]
    partial_s3 = evaluate_soft(schedule, instance, preference_mode="partial")["S3"]
    assert instance.preference_mode == "strict"
    assert default_s3 == pytest.approx(1 / 3)
    assert partial_s3 == pytest.approx(1 / 6)
    assert fitness(schedule, instance, preference_mode="partial")["S3"] == pytest.approx(1 / 6)


def test_preference_mode_is_loaded_from_config(tmp_path):
    folder = tmp_path / "data"
    tiny_instance(folder, preference_rows=[["A", "S1", "V1", 1]])
    config_path = folder / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["preference_mode"] = "partial"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    instance = load_instance(folder)
    assert instance.preference_mode == "partial"
    assert evaluate_soft(tiny_full_schedule(instance), instance)["S3"] == pytest.approx(1 / 6)


def test_min_rest_s1_mode_uses_target_factor_and_is_opt_in(tmp_path):
    instance = tiny_instance(tmp_path / "data", preference_rows=[["A", "S1", "V1", 1]])
    schedule = tiny_full_schedule(instance)
    default_s1 = evaluate_soft(schedule, instance)["S1"]
    min_rest_s1 = evaluate_soft(schedule, instance, s1_mode="min_rest")["S1"]
    assert instance.s1_mode == "jain_cv"
    assert instance.s1_target_factor == 2.0
    assert default_s1 == pytest.approx(0.0)
    assert min_rest_s1 == pytest.approx(1 - 46.5 / 48)
    assert fitness(schedule, instance, s1_mode="min_rest")["S1"] == pytest.approx(min_rest_s1)


def test_min_rest_mode_can_be_configured(tmp_path):
    folder = tmp_path / "data"
    tiny_instance(folder)
    config_path = folder / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.update(s1_mode="min_rest", s1_target_factor=3.0)
    config_path.write_text(json.dumps(config), encoding="utf-8")
    instance = load_instance(folder)
    assert instance.s1_mode == "min_rest"
    assert instance.s1_target_factor == 3.0
    assert evaluate_soft(tiny_full_schedule(instance), instance)["S1"] == pytest.approx(1 - 46.5 / 72)


def test_min_rest_s1_clips_and_handles_teams_with_no_rest_requirement(tmp_path):
    instance = tiny_instance(tmp_path / "data")
    teams = dict(instance.teams)
    teams["A"] = replace(teams["A"], minimum_rest_hours=0)
    instance = replace(instance, teams=teams)
    schedule = [{"match_id": "M1", "date": "2027-01-01", "slot_id": "S1", "venue_id": "V1"},
                {"match_id": "M2", "date": "2027-01-01", "slot_id": "S1", "venue_id": "V2"}]
    score = evaluate_soft(schedule, instance, s1_mode="min_rest")["S1"]
    assert math.isfinite(score) and 0 <= score <= 1


@pytest.mark.parametrize("weights", [(0, 0, 0), (1, 1, 1), (-0.1, 0.6, 0.5), (float("nan"), 0.5, 0.5)])
def test_invalid_weights_are_rejected(weights):
    with pytest.raises(ValueError):
        fitness([], benchmark_instance(), weights)


def test_weights_remain_strict_by_default_but_can_be_normalized():
    with pytest.raises(ValueError, match="sum to 1"):
        normalize_weights((1, 1, 1))
    normalized = normalize_weights((1, 1, 1), auto_normalize=True)
    assert sum(normalized.values()) == pytest.approx(1.0)
    assert list(normalized.values()) == pytest.approx([1 / 3, 1 / 3, 1 / 3])


def test_fitness_auto_normalize_weights_matches_equal_component_average():
    instance = benchmark_instance()
    schedule = reference_schedule()
    result = fitness(schedule, instance, (1, 1, 1), auto_normalize_weights=True)
    assert result["soft_penalty"] == pytest.approx((result["S1"] + result["S2"] + result["S3"]) / 3)


@pytest.mark.parametrize("weights", [(0, 0, 0), (-1, 2, 2), (float("inf"), 1, 1)])
def test_auto_normalize_still_rejects_invalid_weights(weights):
    with pytest.raises(ValueError):
        normalize_weights(weights, auto_normalize=True)


def test_valid_fitness_components_and_weights_are_normalized():
    instance = benchmark_instance()
    result = fitness(reference_schedule(), instance)
    assert result["status"] == "valid"
    assert 0 <= result["soft_penalty"] <= 1
    assert all(0 <= result[key] <= 1 for key in ("S1", "S2", "S3"))
    assert instance.preference_mode == "strict"
    assert instance.s1_mode == "jain_cv"
    assert instance.round_dates_fixed is False


@pytest.mark.parametrize("options", [
    {"preference_mode": "unknown"},
    {"s1_mode": "unknown"},
    {"s1_target_factor": 0},
    {"s1_target_factor": float("nan")},
])
def test_invalid_objective_mode_overrides_are_rejected(tmp_path, options):
    instance = tiny_instance(tmp_path / "data", preference_rows=[["A", "S1", "V1", 1]])
    with pytest.raises(ValueError):
        evaluate_soft(tiny_full_schedule(instance), instance, **options)


def test_structural_loader_rejects_duplicate_team_ids(tmp_path):
    source = DATASET_DIR
    target = tmp_path / "dataset"
    shutil.copytree(source, target)
    rows = list(csv.reader((target / "teams.csv").open(encoding="utf-8-sig", newline="")))
    rows[2][0] = rows[1][0]
    with (target / "teams.csv").open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(rows)
    with pytest.raises(InstanceDataError, match="Duplicate team_id"):
        load_instance(target)


def test_structural_loader_rejects_unknown_match_team(tmp_path):
    source = DATASET_DIR
    target = tmp_path / "dataset"
    shutil.copytree(source, target)
    path = target / "matches.csv"
    rows = list(csv.reader(path.open(encoding="utf-8-sig", newline="")))
    rows[1][2] = "MISSING_TEAM"
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(rows)
    with pytest.raises(InstanceDataError, match="distinct known teams"):
        load_instance(target)


def test_preference_scope_must_be_explicit_when_preferences_exist(tmp_path):
    folder = tmp_path / "data"
    tiny_instance(folder, preference_rows=[["A", "S1", "V1", 1]])
    config_path = folder / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    del config["preference_evaluation"]
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(InstanceDataError, match="preference_evaluation"):
        load_instance(folder)


def test_exporter_writes_required_columns(tmp_path):
    from scheduling.export import RESULT_COLUMNS, experiment_row, export_experiment_results

    instance = benchmark_instance()
    schedule = reference_schedule()
    hard = validate(schedule, instance)
    scored = fitness(schedule, instance)
    row = experiment_row("benchmark", "Greedy", 42, {"seed": 42}, hard, scored, 1.25)
    destination = export_experiment_results([row], tmp_path / "experiment_results.csv")
    with destination.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert tuple(reader.fieldnames) == RESULT_COLUMNS
        assert len(list(reader)) == 1


@pytest.mark.parametrize(("team_count", "venue_count", "day_count"), [(8, 4, 15), (12, 6, 23)])
def test_generated_instance_uses_shared_validator_and_fitness(tmp_path, team_count, venue_count, day_count):
    folder = tmp_path / f"generated_{team_count}"
    generate_instance(folder, num_teams=team_count, num_venues=venue_count,
                      num_slots=4, num_days=day_count, start_date="2028-02-01")
    source = load_dataset(folder)
    schedule = generate_greedy_schedule(build_problem(source))
    instance = load_instance(folder)
    hard = validate(schedule, instance)
    scored = fitness(schedule, instance)
    assert len(instance.matches) == team_count * (team_count - 1) // 2
    assert hard["feasible"] and hard["H_total"] == 0
    assert scored["feasible"] and scored["fitness"] <= 1


def test_sensitivity_compares_all_modes_on_one_shared_sample(tmp_path, monkeypatch):
    from scheduling import sensitivity

    instance = tiny_instance(tmp_path / "data", preference_rows=[["A", "S1", "V1", 1]])
    reference = tiny_full_schedule(instance)
    calls = []

    def fake_samples(given_instance, given_reference, count, seed):
        calls.append((count, seed))
        return [given_reference, [dict(row) for row in given_reference]]

    monkeypatch.setattr(sensitivity, "random_feasible_schedules", fake_samples)
    report = sensitivity.sensitivity_report(instance, reference, count=2, seed=9)
    assert calls == [(2, 9)]
    assert set(report) == {"strict/jain_cv", "strict/min_rest", "partial/jain_cv", "partial/min_rest"}
    for terms in report.values():
        assert set(terms) == {"S1", "S2", "S3"}
        for term, values in terms.items():
            weight = {"S1": 0.40, "S2": 0.30, "S3": 0.30}[term]
            assert values["weighted_std"] == pytest.approx(weight * values["std"])
