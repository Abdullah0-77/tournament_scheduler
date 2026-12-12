"""
Unit tests for the Genetic Algorithm module.

Tests use small generated instances (4 and 8 teams) to run quickly.
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import replace
from datetime import date, time
from pathlib import Path

import pytest

import genetic_algorithm as ga_module
from dataset_generator import generate_instance
from data_loader import load_dataset
from problem_model import build_problem, create_match_dictionary
from scheduling import fitness as official_fitness, load_instance, validate

from genetic_algorithm import (
    GAConfig,
    GAResult,
    Individual,
    _INVALID_PENALTY,
    _build_match_lookup,
    _get_round_dates,
    crossover,
    evaluate,
    generate_greedy_individual,
    generate_random_individual,
    initialize_population,
    mutate,
    repair,
    run_ga,
    save_fitness_history,
    tournament_selection,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def small_instance_4(tmp_path):
    """Generate a 4-team instance for quick tests."""
    folder = tmp_path / "data_4"
    generate_instance(str(folder), num_teams=4, num_venues=2, num_slots=2,
                      num_days=10, start_date="2027-01-01")
    data = load_dataset(str(folder))
    instance = load_instance(str(folder))
    problem = build_problem(data)
    return problem, instance, str(folder)


@pytest.fixture
def small_instance_8(tmp_path):
    """Generate an 8-team instance."""
    folder = tmp_path / "data_8"
    generate_instance(str(folder), num_teams=8, num_venues=4, num_slots=4,
                      num_days=15, start_date="2027-01-01")
    data = load_dataset(str(folder))
    instance = load_instance(str(folder))
    problem = build_problem(data)
    return problem, instance, str(folder)


def _feasible_round_schedule(problem):
    """Build a simple official-valid schedule with rounds two days apart."""
    dates = problem["dates"]
    slots = problem["slots"]
    venues = problem["venues"]
    by_round = {}
    for match in problem["matches"]:
        by_round.setdefault(int(match["round"]), []).append(match)

    schedule = []
    for round_id, matches in sorted(by_round.items()):
        day = dates[(round_id - 1) * 2]
        for index, match in enumerate(matches):
            schedule.append(create_match_dictionary(
                match, round_id, day, slots[0]["slot_id"],
                venues[index % len(venues)]["venue_id"],
            ))
    return schedule


def _one_and_a_half_hour_rest(instance):
    """Use a 90-minute rest rule and a one-hour inter-slot gap."""
    teams = {
        team_id: replace(team, minimum_rest_hours=1.5)
        for team_id, team in instance.teams.items()
    }
    slots = dict(instance.slots)
    slot_ids = list(slots)
    slots[slot_ids[1]] = replace(
        slots[slot_ids[1]], start_time=time(10, 30)
    )
    return replace(instance, teams=teams, slots=slots)


# ---------------------------------------------------------------------------
# 1. Population initialization produces complete chromosomes
# ---------------------------------------------------------------------------

class TestPopulationInitialization:

    def test_population_has_correct_size(self, small_instance_4):
        problem, instance, folder = small_instance_4
        config = GAConfig(population_size=10, random_seed=42)
        pop = initialize_population(problem, instance, config, folder)
        assert len(pop) == 10

    def test_chromosomes_are_complete(self, small_instance_4):
        problem, instance, folder = small_instance_4
        config = GAConfig(population_size=5, random_seed=42)
        pop = initialize_population(problem, instance, config, folder)
        expected_ids = {m["match_id"] for m in problem["matches"]}
        for ind in pop:
            chrom_ids = {g["match_id"] for g in ind.chromosome}
            assert chrom_ids == expected_ids, "Chromosome must contain every required match"

    def test_no_duplicate_matches_in_chromosome(self, small_instance_4):
        problem, instance, folder = small_instance_4
        config = GAConfig(population_size=5, random_seed=42)
        pop = initialize_population(problem, instance, config, folder)
        for ind in pop:
            ids = [g["match_id"] for g in ind.chromosome]
            assert len(ids) == len(set(ids)), "No duplicate match IDs allowed"


# ---------------------------------------------------------------------------
# 2. Each chromosome contains every required match exactly once
# ---------------------------------------------------------------------------

class TestMatchCompleteness:

    def test_random_individual_completeness(self, small_instance_4):
        problem, instance, folder = small_instance_4
        round_dates = _get_round_dates(problem, instance)
        chrom = generate_random_individual(problem, round_dates, smart=True)
        expected = {m["match_id"] for m in problem["matches"]}
        actual = {g["match_id"] for g in chrom}
        assert actual == expected

    def test_random_individual_no_duplicates(self, small_instance_4):
        problem, instance, folder = small_instance_4
        round_dates = _get_round_dates(problem, instance)
        chrom = generate_random_individual(problem, round_dates, smart=False)
        ids = [g["match_id"] for g in chrom]
        assert len(ids) == len(set(ids))


# ---------------------------------------------------------------------------
# 3. Fixed round membership is preserved
# ---------------------------------------------------------------------------

class TestFixedRounds:

    def test_round_membership_preserved_in_population(self, small_instance_4):
        problem, instance, folder = small_instance_4
        if not instance.fixed_rounds:
            pytest.skip("Instance does not have fixed rounds")
        config = GAConfig(population_size=5, random_seed=42)
        pop = initialize_population(problem, instance, config, folder)
        match_rounds = {m.match_id: m.round_id for m in instance.matches.values()}
        for ind in pop:
            for gene in ind.chromosome:
                expected_round = match_rounds.get(gene["match_id"])
                if expected_round is not None:
                    assert gene["round"] == expected_round

    def test_round_membership_preserved_after_mutation(self, small_instance_4):
        problem, instance, folder = small_instance_4
        if not instance.fixed_rounds:
            pytest.skip("Instance does not have fixed rounds")
        config = GAConfig(population_size=5, random_seed=42)
        pop = initialize_population(problem, instance, config, folder)
        round_dates = _get_round_dates(problem, instance)
        match_rounds = {m.match_id: m.round_id for m in instance.matches.values()}
        for ind in pop:
            mutated = mutate(ind.chromosome, problem, round_dates, prob=0.5)
            for gene in mutated:
                expected_round = match_rounds.get(gene["match_id"])
                if expected_round is not None:
                    assert gene["round"] == expected_round


# ---------------------------------------------------------------------------
# 4. Selection returns a valid individual
# ---------------------------------------------------------------------------

class TestSelection:

    def test_selection_returns_individual(self, small_instance_4):
        problem, instance, folder = small_instance_4
        config = GAConfig(population_size=10, random_seed=42)
        pop = initialize_population(problem, instance, config, folder)
        selected = tournament_selection(pop, k=3)
        assert isinstance(selected, Individual)

    def test_selection_returns_from_population(self, small_instance_4):
        problem, instance, folder = small_instance_4
        config = GAConfig(population_size=10, random_seed=42)
        pop = initialize_population(problem, instance, config, folder)
        selected = tournament_selection(pop, k=3)
        assert any(ind is selected for ind in pop)

    def test_selection_does_not_modify_population(self, small_instance_4):
        problem, instance, folder = small_instance_4
        config = GAConfig(population_size=10, random_seed=42)
        pop = initialize_population(problem, instance, config, folder)
        original_len = len(pop)
        original_fitness = [ind.fitness_value for ind in pop]
        for _ in range(20):
            tournament_selection(pop, k=3)
        assert len(pop) == original_len
        assert [ind.fitness_value for ind in pop] == original_fitness


# ---------------------------------------------------------------------------
# 5. Crossover preserves match identity
# ---------------------------------------------------------------------------

class TestCrossover:

    def test_crossover_preserves_match_ids(self, small_instance_4):
        problem, instance, folder = small_instance_4
        config = GAConfig(population_size=10, random_seed=42)
        pop = initialize_population(problem, instance, config, folder)
        expected_ids = {m["match_id"] for m in problem["matches"]}

        parent_a, parent_b = pop[0], pop[1]
        child_chrom = crossover(parent_a, parent_b, prob=1.0)
        child_ids = {g["match_id"] for g in child_chrom}
        assert child_ids == expected_ids

    def test_crossover_does_not_modify_parents(self, small_instance_4):
        problem, instance, folder = small_instance_4
        config = GAConfig(population_size=10, random_seed=42)
        pop = initialize_population(problem, instance, config, folder)

        parent_a, parent_b = pop[0], pop[1]
        orig_a = copy.deepcopy(parent_a.chromosome)
        orig_b = copy.deepcopy(parent_b.chromosome)

        crossover(parent_a, parent_b, prob=1.0)

        assert parent_a.chromosome == orig_a
        assert parent_b.chromosome == orig_b


# ---------------------------------------------------------------------------
# 6. Mutation does not modify the original parent
# ---------------------------------------------------------------------------

class TestMutation:

    def test_mutation_does_not_modify_original(self, small_instance_4):
        problem, instance, folder = small_instance_4
        config = GAConfig(population_size=5, random_seed=42)
        pop = initialize_population(problem, instance, config, folder)
        round_dates = _get_round_dates(problem, instance)

        original = copy.deepcopy(pop[0].chromosome)
        mutated = mutate(pop[0].chromosome, problem, round_dates, prob=1.0)
        assert pop[0].chromosome == original

    def test_mutation_preserves_match_ids(self, small_instance_4):
        problem, instance, folder = small_instance_4
        config = GAConfig(population_size=5, random_seed=42)
        pop = initialize_population(problem, instance, config, folder)
        round_dates = _get_round_dates(problem, instance)
        expected_ids = {m["match_id"] for m in problem["matches"]}

        mutated = mutate(pop[0].chromosome, problem, round_dates, prob=1.0)
        actual_ids = {g["match_id"] for g in mutated}
        assert actual_ids == expected_ids


# ---------------------------------------------------------------------------
# 7. Repair handles invalid candidates
# ---------------------------------------------------------------------------

class TestRepair:

    def test_repair_restores_missing_matches(self, small_instance_4):
        problem, instance, folder = small_instance_4
        round_dates = _get_round_dates(problem, instance)
        expected_ids = {m["match_id"] for m in problem["matches"]}

        # Remove some matches
        config = GAConfig(population_size=5, random_seed=42)
        pop = initialize_population(problem, instance, config, folder)
        broken = pop[0].chromosome[:3]  # Only keep 3 out of 6

        repaired = repair(broken, problem, instance, round_dates)
        repaired_ids = {g["match_id"] for g in repaired}
        assert repaired_ids == expected_ids

    def test_repair_removes_duplicates(self, small_instance_4):
        problem, instance, folder = small_instance_4
        round_dates = _get_round_dates(problem, instance)

        config = GAConfig(population_size=5, random_seed=42)
        pop = initialize_population(problem, instance, config, folder)
        duplicated = pop[0].chromosome + [copy.deepcopy(pop[0].chromosome[0])]

        repaired = repair(duplicated, problem, instance, round_dates)
        ids = [g["match_id"] for g in repaired]
        assert len(ids) == len(set(ids))


# ---------------------------------------------------------------------------
# 7b. Repair resolves hard-constraint violations (H1-H6)
# ---------------------------------------------------------------------------

class TestRepairHardConstraints:
    """Repair must reach full scheduling feasibility (H1-H6 = 0), not merely a
    structurally valid (deduplicated/completed) chromosome."""

    def test_repair_reaches_official_feasibility_4teams(self, small_instance_4):
        problem, instance, folder = small_instance_4
        round_dates = _get_round_dates(problem, instance)
        random.seed(2024)
        broken = generate_random_individual(problem, round_dates, smart=False)
        repaired = repair(broken, problem, instance, round_dates)
        report = validate(repaired, instance)
        assert report["feasible"] is True
        assert report["H_total"] == 0
        assert all(report[f"H{i}"] == 0 for i in range(1, 7))

    def test_repair_reaches_official_feasibility_8teams(self, small_instance_8):
        problem, instance, folder = small_instance_8
        round_dates = _get_round_dates(problem, instance)
        random.seed(2024)
        broken = generate_random_individual(problem, round_dates, smart=False)
        before = validate(broken, instance)
        repaired = repair(broken, problem, instance, round_dates)
        after = validate(repaired, instance)
        assert after["feasible"] is True
        assert after["H_total"] == 0
        # Repair must never increase the number of hard violations.
        assert after["H_total"] <= before["H_total"]

    def test_repair_removes_minimum_rest_violations(self, small_instance_8):
        problem, instance, folder = small_instance_8
        round_dates = _get_round_dates(problem, instance)
        random.seed(2024)
        broken = generate_random_individual(problem, round_dates, smart=False)
        before = validate(broken, instance)
        if not before["H6"]:
            pytest.skip("random chromosome had no H6 violation to repair")
        repaired = repair(broken, problem, instance, round_dates)
        after = validate(repaired, instance)
        assert after["H6"] == 0
        assert after["H6_shortfall_hours"] == 0

    def test_repair_removes_team_clash_violations(self, small_instance_8):
        problem, instance, folder = small_instance_8
        round_dates = _get_round_dates(problem, instance)
        random.seed(2024)
        broken = generate_random_individual(problem, round_dates, smart=False)
        before = validate(broken, instance)
        if not before["H2"]:
            pytest.skip("random chromosome had no H2 violation to repair")
        repaired = repair(broken, problem, instance, round_dates)
        assert validate(repaired, instance)["H2"] == 0

    def test_repair_keeps_every_match_exactly_once(self, small_instance_8):
        problem, instance, folder = small_instance_8
        round_dates = _get_round_dates(problem, instance)
        random.seed(2024)
        broken = generate_random_individual(problem, round_dates, smart=False)
        repaired = repair(broken, problem, instance, round_dates)
        expected = sorted(m["match_id"] for m in problem["matches"])
        assert sorted(g["match_id"] for g in repaired) == expected

    def test_repair_is_idempotent(self, small_instance_8):
        problem, instance, folder = small_instance_8
        round_dates = _get_round_dates(problem, instance)
        random.seed(2024)
        broken = generate_random_individual(problem, round_dates, smart=False)
        once = repair(broken, problem, instance, round_dates)
        twice = repair(once, problem, instance, round_dates)
        # Re-repairing a feasible chromosome must not reintroduce violations.
        assert validate(once, instance)["feasible"] is True
        assert validate(twice, instance)["H_total"] == 0

    def test_repair_preserves_feasible_solution(self, small_instance_4):
        problem, instance, folder = small_instance_4
        round_dates = _get_round_dates(problem, instance)
        greedy = generate_greedy_individual(problem)
        if greedy is None or not validate(greedy, instance)["feasible"]:
            pytest.skip("greedy baseline is not feasible on this instance")
        repaired = repair(greedy, problem, instance, round_dates)
        assert validate(repaired, instance)["feasible"] is True

    def test_repair_respects_fixed_round_membership(self, small_instance_8):
        problem, instance, folder = small_instance_8
        if not instance.fixed_rounds:
            pytest.skip("Instance does not have fixed rounds")
        round_dates = _get_round_dates(problem, instance)
        random.seed(2024)
        broken = generate_random_individual(problem, round_dates, smart=False)
        repaired = repair(broken, problem, instance, round_dates)
        match_rounds = {m.match_id: m.round_id for m in instance.matches.values()}
        for gene in repaired:
            expected = match_rounds.get(gene["match_id"])
            if expected is not None:
                assert gene["round"] == expected


class TestRepairGlobalConstraintRegressions:

    def test_repair_stops_at_unavoidable_daily_limit_lower_bound(
            self, small_instance_4, monkeypatch):
        problem, base_instance, _ = small_instance_4
        instance = replace(
            base_instance,
            teams={
                team_id: replace(team, minimum_rest_hours=0.0)
                for team_id, team in base_instance.teams.items()
            },
        )
        dates = problem["dates"][:2]
        round_dates = {
            int(match["round"]): list(dates) for match in problem["matches"]
        }
        by_round = {}
        for match in problem["matches"]:
            by_round.setdefault(int(match["round"]), []).append(match)

        schedule = []
        for round_id, matches in sorted(by_round.items()):
            day_index = 0 if round_id <= 2 else 1
            slot_index = round_id - 1 if round_id <= 2 else 0
            for index, match in enumerate(matches):
                schedule.append(create_match_dictionary(
                    match, round_id, dates[day_index],
                    problem["slots"][slot_index]["slot_id"],
                    problem["venues"][index % len(problem["venues"])]["venue_id"],
                ))

        assert validate(schedule, instance)["H_total"] == 0
        assert ga_module._daily_limit_lower_bound(problem, round_dates, 1) == 4
        assert ga_module._daily_limit_report(schedule, 1)["violation_count"] == 4
        monkeypatch.setattr(
            ga_module, "_candidate_placements",
            lambda *_args, **_kwargs: pytest.fail("unnecessary candidate search"),
        )

        repaired = repair(
            schedule, problem, instance, round_dates,
            max_matches_per_team_per_day=1,
        )

        assert repaired == schedule

    def test_daily_limit_reports_fourth_match_when_cap_is_three(self):
        schedule = [
            {"team_a": "T01", "team_b": f"T0{index}", "date": "2025-06-14"}
            for index in range(2, 6)
        ]

        report = ga_module._daily_limit_report(schedule, 3)

        assert report["maximum_observed"] == 4
        assert report["violation_count"] == 1

    def test_eight_team_two_day_cap_has_eight_unavoidable_excess_matches(
            self, small_instance_8):
        problem, _, _ = small_instance_8
        allowed_dates = problem["dates"][:2]
        round_dates = {
            int(match["round"]): list(allowed_dates)
            for match in problem["matches"]
        }

        assert ga_module._daily_limit_lower_bound(problem, round_dates, 3) == 8

    def test_repairs_overlapping_team_matches(self, small_instance_4):
        problem, instance, _ = small_instance_4
        broken = _feasible_round_schedule(problem)
        team_matches = [gene for gene in broken
                        if "T01" in (gene["team_a"], gene["team_b"])]
        team_matches[1]["date"] = team_matches[0]["date"]
        team_matches[1]["slot_id"] = team_matches[0]["slot_id"]
        before = validate(broken, instance)
        assert before["H2"] > 0

        repaired = repair(broken, problem, instance, _get_round_dates(problem, instance))
        after = validate(repaired, instance)

        assert after["H2"] == 0
        assert after["H1"] == 0

    def test_repairs_insufficient_90_minute_rest(self, small_instance_4):
        problem, base_instance, _ = small_instance_4
        instance = _one_and_a_half_hour_rest(base_instance)
        broken = _feasible_round_schedule(problem)
        team_matches = sorted(
            (gene for gene in broken if "T01" in (gene["team_a"], gene["team_b"])),
            key=lambda gene: gene["round"],
        )
        team_matches[1]["date"] = team_matches[0]["date"]
        team_matches[1]["slot_id"] = list(instance.slots)[1]
        before = validate(broken, instance)
        assert before["H2"] == 0
        assert before["H6"] > 0

        repaired = repair(broken, problem, instance, _get_round_dates(problem, instance))
        after = validate(repaired, instance)

        assert after["H6"] == 0
        assert after["H6_shortfall_hours"] == 0

    def test_repairs_combined_overlap_and_rest_violations(self, small_instance_4):
        problem, instance, _ = small_instance_4
        broken = _feasible_round_schedule(problem)
        team_matches = [gene for gene in broken
                        if "T01" in (gene["team_a"], gene["team_b"])]
        team_matches[1]["date"] = team_matches[0]["date"]
        team_matches[1]["slot_id"] = team_matches[0]["slot_id"]
        before = validate(broken, instance)
        assert before["H2"] > 0
        assert before["H6"] > 0

        repaired = repair(broken, problem, instance, _get_round_dates(problem, instance))
        after = validate(repaired, instance)

        assert after["H2"] == 0
        assert after["H6"] == 0

    def test_repairs_enabled_daily_match_limit_without_changing_official_constraints(
            self, small_instance_4):
        problem, base_instance, _ = small_instance_4
        instance = replace(
            base_instance,
            teams={
                team_id: replace(team, minimum_rest_hours=0.0)
                for team_id, team in base_instance.teams.items()
            },
        )
        by_round = {}
        for match in problem["matches"]:
            by_round.setdefault(int(match["round"]), []).append(match)

        schedule = []
        dates = problem["dates"]
        slots = problem["slots"]
        venues = problem["venues"]
        for round_id, matches in sorted(by_round.items()):
            day_index = 0 if round_id <= 2 else round_id - 2
            slot_index = round_id - 1 if round_id <= 2 else 0
            for index, match in enumerate(matches):
                schedule.append(create_match_dictionary(
                    match, round_id, dates[day_index],
                    slots[slot_index]["slot_id"],
                    venues[index % len(venues)]["venue_id"],
                ))

        official_before = validate(schedule, instance)
        assert official_before["feasible"] is True
        evaluated_before = evaluate(schedule, instance, max_matches_per_team_per_day=1)
        assert evaluated_before.feasible is False
        assert evaluated_before.fitness_result["hard_violations"] == 0
        assert evaluated_before.fitness_result["application_constraints"]["violation_count"] > 0

        repaired = repair(
            schedule, problem, instance, _get_round_dates(problem, instance),
            max_matches_per_team_per_day=1,
        )
        official_after = validate(repaired, instance)
        evaluated_after = evaluate(repaired, instance, max_matches_per_team_per_day=1)

        assert official_after["H_total"] == 0
        assert evaluated_after.fitness_result["application_constraints"]["violation_count"] == 0
        assert evaluated_after.feasible is True

    def test_rejects_relocation_that_trades_overlap_for_availability(
            self, small_instance_4, monkeypatch):
        problem, instance, _ = small_instance_4
        broken = _feasible_round_schedule(problem)
        team_matches = [gene for gene in broken
                        if "T01" in (gene["team_a"], gene["team_b"])]
        for gene in team_matches:
            gene["date"] = team_matches[0]["date"]
            gene["slot_id"] = team_matches[0]["slot_id"]

        selected = team_matches[0]
        target = (
            problem["dates"][-1],
            problem["slots"][-1]["slot_id"],
            problem["venues"][-1]["venue_id"],
        )
        problem = copy.deepcopy(problem)
        problem["venue_availability"][(target[2], target[0], target[1])] = False
        venue_availability = dict(instance.venue_availability)
        from datetime import date as date_type
        venue_availability[(target[2], date_type.fromisoformat(target[0]), target[1])] = False
        instance = replace(instance, venue_availability=venue_availability)
        before = validate(broken, instance)
        assert before["H2"] > 0
        assert before["H5"] == 0

        def only_trading_move(gene, _problem, _round_dates):
            return [target] if gene["match_id"] == selected["match_id"] else []

        monkeypatch.setattr(ga_module, "_candidate_placements", only_trading_move)
        repaired = repair(broken, problem, instance, _get_round_dates(problem, instance))
        after = validate(repaired, instance)

        assert after["H5"] == before["H5"]
        assert after["H_total"] <= before["H_total"]
        assert repaired == broken

    def test_reports_impossible_fixed_date_placement(self, small_instance_8):
        problem, instance, _ = small_instance_8
        day = date.fromisoformat(problem["dates"][0])
        rounds = {int(match["round"]) for match in problem["matches"]}
        fixed_dates = {round_id: frozenset({day}) for round_id in rounds}
        fixed_instance = replace(
            instance, round_dates_fixed=True, round_dates=fixed_dates
        )
        round_dates = {round_id: [day.isoformat()] for round_id in rounds}

        repaired = repair(
            _feasible_round_schedule(problem), problem, fixed_instance, round_dates
        )
        report = validate(repaired, fixed_instance)

        assert report["status"] == "valid"
        assert report["feasible"] is False
        assert report["H2"] > 0
        assert all(gene["date"] == day.isoformat() for gene in repaired)

    def test_leaves_already_feasible_schedule_unchanged(self, small_instance_4):
        problem, instance, _ = small_instance_4
        feasible = _feasible_round_schedule(problem)

        repaired = repair(feasible, problem, instance, _get_round_dates(problem, instance))

        assert validate(feasible, instance)["feasible"] is True
        assert repaired == feasible

    def test_preserves_fixed_rounds_and_fixed_dates(self, small_instance_4):
        problem, instance, _ = small_instance_4
        schedule = _feasible_round_schedule(problem)
        rounds = {int(match["round"]) for match in problem["matches"]}
        dates_by_round = {
            round_id: date.fromisoformat(problem["dates"][(round_id - 1) * 2])
            for round_id in rounds
        }
        fixed_instance = replace(
            instance,
            round_dates_fixed=True,
            round_dates={round_id: frozenset({day})
                         for round_id, day in dates_by_round.items()},
        )
        for gene in schedule:
            if gene["round"] == min(rounds):
                gene["date"] = problem["dates"][-1]
                gene["round"] = max(rounds)
                break

        repaired = repair(
            schedule, problem, fixed_instance,
            {round_id: [day.isoformat()] for round_id, day in dates_by_round.items()},
        )
        report = validate(repaired, fixed_instance)

        assert report["status"] == "valid"
        assert report["H1"] == 0
        for gene in repaired:
            match = fixed_instance.matches[gene["match_id"]]
            assert gene["round"] == match.round_id
            assert date.fromisoformat(gene["date"]) == dates_by_round[match.round_id]

    def test_budget_exhaustion_preserves_official_violation_report(
            self, small_instance_4, monkeypatch):
        problem, instance, _ = small_instance_4
        broken = _feasible_round_schedule(problem)
        team_matches = [gene for gene in broken
                        if "T01" in (gene["team_a"], gene["team_b"])]
        team_matches[1]["date"] = team_matches[0]["date"]
        team_matches[1]["slot_id"] = team_matches[0]["slot_id"]
        before = validate(broken, instance)
        monkeypatch.setattr(ga_module, "_MAX_REPAIR_EVALUATIONS", 0)

        repaired = repair(broken, problem, instance, _get_round_dates(problem, instance))
        after = validate(repaired, instance)

        assert after["feasible"] is False
        assert after["H_total"] == before["H_total"]
        assert after["H2"] == before["H2"]

    def test_repair_does_not_mutate_parent_chromosome(self, small_instance_4):
        problem, instance, _ = small_instance_4
        parent = _feasible_round_schedule(problem)
        team_matches = [gene for gene in parent
                        if "T01" in (gene["team_a"], gene["team_b"])]
        team_matches[1]["date"] = team_matches[0]["date"]
        team_matches[1]["slot_id"] = team_matches[0]["slot_id"]
        original = copy.deepcopy(parent)

        repaired = repair(parent, problem, instance, _get_round_dates(problem, instance))

        assert parent == original
        assert validate(repaired, instance)["H_total"] <= validate(parent, instance)["H_total"]

    def test_official_global_hard_constraint_vector_never_increases(self, small_instance_4):
        problem, instance, _ = small_instance_4
        broken = _feasible_round_schedule(problem)
        team_matches = [gene for gene in broken
                        if "T01" in (gene["team_a"], gene["team_b"])]
        team_matches[1]["date"] = team_matches[0]["date"]
        team_matches[1]["slot_id"] = team_matches[0]["slot_id"]
        before = validate(broken, instance)

        repaired = repair(broken, problem, instance, _get_round_dates(problem, instance))
        after = validate(repaired, instance)

        assert after["status"] == "valid"
        assert after["H_total"] <= before["H_total"]
        assert all(after[f"H{i}"] <= before[f"H{i}"] for i in range(1, 7))
        assert after["H6_shortfall_hours"] <= before["H6_shortfall_hours"]

    def test_normalizes_structurally_invalid_gene_before_repair(self, small_instance_4):
        problem, instance, _ = small_instance_4
        broken = _feasible_round_schedule(problem)
        broken[0].pop("date")
        broken[1]["slot_id"] = "unknown-slot"
        broken[2]["team_a"] = "unknown-team"
        assert validate(broken, instance)["status"] == "invalid_candidate"

        repaired = repair(broken, problem, instance, _get_round_dates(problem, instance))
        report = validate(repaired, instance)

        expected = [match["match_id"] for match in problem["matches"]]
        assert sorted(gene["match_id"] for gene in repaired) == sorted(expected)
        assert report["status"] == "valid"
        assert report["feasible"] == (report["H_total"] == 0)

    def test_rejects_structural_completion_that_adds_hard_violations(
            self, small_instance_4, monkeypatch):
        problem, instance, _ = small_instance_4
        schedule = _feasible_round_schedule(problem)
        missing = schedule.pop()
        duplicate = copy.deepcopy(schedule[0])
        duplicate["date"] = problem["dates"][-1]
        schedule.append(duplicate)
        before = validate(schedule, instance)
        unique_partial = []
        seen = set()
        for gene in schedule:
            if gene["match_id"] not in seen:
                unique_partial.append(gene)
                seen.add(gene["match_id"])
        baseline = validate(unique_partial, instance)
        shared_match = next(
            gene for gene in unique_partial
            if {gene["team_a"], gene["team_b"]}
            & {missing["team_a"], missing["team_b"]}
        )
        harmful = (
            shared_match["date"], shared_match["slot_id"],
            next(venue["venue_id"] for venue in problem["venues"]
                 if venue["venue_id"] != shared_match["venue_id"]),
        )
        hypothetical = copy.deepcopy(unique_partial)
        hypothetical.append(create_match_dictionary(
            next(match for match in problem["matches"]
                 if match["match_id"] == missing["match_id"]),
            missing["round"], *harmful,
        ))
        harmful_report = validate(hypothetical, instance)
        assert before["status"] == "valid"
        assert harmful_report["H1"] < baseline["H1"]
        assert harmful_report["H2"] > baseline["H2"]

        def only_harmful_placement(gene, _problem, _round_dates):
            return [harmful] if gene["match_id"] == missing["match_id"] else []

        monkeypatch.setattr(ga_module, "_candidate_placements", only_harmful_placement)
        with pytest.raises(ValueError, match="without increasing"):
            repair(schedule, problem, instance, _get_round_dates(problem, instance))

    def test_uses_bounded_coordinated_relocations_at_a_local_optimum(
            self, small_instance_8, monkeypatch):
        problem, instance, _ = small_instance_8
        schedule = _feasible_round_schedule(problem)
        team_matches = sorted(
            (gene for gene in schedule if "T01" in (gene["team_a"], gene["team_b"])),
            key=lambda gene: gene["round"],
        )
        first, second, third = team_matches[:3]
        day = problem["dates"][-1]
        first["date"] = second["date"] = third["date"] = day
        first["slot_id"] = second["slot_id"] = problem["slots"][0]["slot_id"]
        third["slot_id"] = problem["slots"][1]["slot_id"]
        for gene, venue in zip(
                (first, second, third), problem["venues"][:3]):
            gene["venue_id"] = venue["venue_id"]
        assert len({first["venue_id"], second["venue_id"], third["venue_id"]}) == 3
        first_alt = problem["slots"][1]["slot_id"]
        third_alt = problem["slots"][2]["slot_id"]

        def constrained_placements(gene, _problem, _round_dates):
            if gene["match_id"] == first["match_id"]:
                return [(day, first_alt, first["venue_id"])]
            if gene["match_id"] == third["match_id"]:
                return [(day, third_alt, third["venue_id"])]
            return []

        monkeypatch.setattr(ga_module, "_candidate_placements", constrained_placements)
        round_dates = _get_round_dates(problem, instance)
        before = validate(schedule, instance)
        direct_first = copy.deepcopy(schedule)
        first_index = next(i for i, gene in enumerate(direct_first)
                           if gene["match_id"] == first["match_id"])
        direct_first[first_index]["slot_id"] = first_alt
        direct_report = validate(direct_first, instance)
        assert before["H_total"] > 0
        assert direct_report["H_total"] == before["H_total"]

        repaired = repair(schedule, problem, instance, round_dates)
        after = validate(repaired, instance)

        assert after["H_total"] < before["H_total"]
        assert all(after[f"H{i}"] <= before[f"H{i}"] for i in range(1, 7))
        assert len({gene["match_id"] for gene in repaired}) == len(problem["matches"])

    def test_reports_impossible_fixed_dates(self, small_instance_8):
        problem, instance, _ = small_instance_8
        day = date.fromisoformat(problem["dates"][0])
        rounds = {int(match["round"]) for match in problem["matches"]}
        fixed_instance = replace(
            instance,
            round_dates_fixed=True,
            round_dates={round_id: frozenset({day}) for round_id in rounds},
        )
        round_dates = {round_id: [day.isoformat()] for round_id in rounds}

        repaired = repair(
            _feasible_round_schedule(problem), problem, fixed_instance, round_dates
        )
        report = validate(repaired, fixed_instance)

        assert report["status"] == "valid"
        assert report["feasible"] is False
        assert report["H_total"] > 0
        assert len({gene["match_id"] for gene in repaired}) == len(problem["matches"])

    def test_invalid_start_is_never_reported_feasible(self, small_instance_8):
        problem, instance, _ = small_instance_8
        day = date.fromisoformat(problem["dates"][0])
        rounds = {int(match["round"]) for match in problem["matches"]}
        fixed_instance = replace(
            instance,
            round_dates_fixed=True,
            round_dates={round_id: frozenset({day}) for round_id in rounds},
        )
        round_dates = {round_id: [day.isoformat()] for round_id in rounds}
        broken = _feasible_round_schedule(problem)
        broken[0].pop("slot_id")

        repaired = repair(broken, problem, fixed_instance, round_dates)
        report = validate(repaired, fixed_instance)
        evaluated = evaluate(repaired, fixed_instance)

        assert report["status"] == "valid"
        assert report["feasible"] == (report["H_total"] == 0)
        assert evaluated.feasible is report["feasible"]
        assert report["feasible"] is False


# ---------------------------------------------------------------------------
# 7c. GA end-to-end produces a feasible schedule (official validation)
# ---------------------------------------------------------------------------

class TestGAFeasibilityIntegration:

    def test_ga_returns_feasible_schedule_small_instance(self, small_instance_4):
        problem, instance, folder = small_instance_4
        config = GAConfig(
            population_size=16,
            num_elites=2,
            max_generations=8,
            random_seed=42,
            verbose=False,
        )
        result = run_ga(problem, instance, config, folder)
        report = validate(result.best_schedule, instance)
        assert report["feasible"] is True
        assert report["H_total"] == 0

    def test_ga_initial_population_repair_enforces_daily_limit(self, small_instance_4):
        problem, instance, folder = small_instance_4
        config = GAConfig(
            population_size=4,
            num_elites=1,
            max_generations=1,
            random_seed=42,
            verbose=False,
            max_matches_per_team_per_day=1,
        )

        result = run_ga(problem, instance, config, folder)

        assert result.best_individual.feasible is True
        assert result.best_individual.fitness_result["application_constraints"][
            "violation_count"
        ] == 0
        assert validate(result.best_schedule, instance)["feasible"] is True


# ---------------------------------------------------------------------------
# 8. Elitism preserves the best 2 individuals exactly
# ---------------------------------------------------------------------------

class TestElitism:

    def test_elites_survive(self, small_instance_4):
        problem, instance, folder = small_instance_4
        config = GAConfig(
            population_size=20,
            max_generations=5,
            num_elites=2,
            random_seed=42,
            verbose=False,
        )
        result = run_ga(problem, instance, config, folder)
        # The global best should be at least as good as or better than any
        # generation's best (since elitism preserves the best)
        for rec in result.history:
            if rec.best_fitness != _INVALID_PENALTY:
                assert result.best_individual.fitness_value <= rec.best_fitness + 1e-9


# ---------------------------------------------------------------------------
# 9. Population size remains constant
# ---------------------------------------------------------------------------

class TestPopulationSize:

    def test_population_size_constant(self, small_instance_4):
        """Run GA and verify population size is maintained (checked via history)."""
        problem, instance, folder = small_instance_4
        config = GAConfig(
            population_size=15,
            max_generations=10,
            random_seed=42,
            verbose=False,
        )
        result = run_ga(problem, instance, config, folder)
        for rec in result.history:
            total = rec.num_feasible + rec.num_infeasible
            assert total == config.population_size


# ---------------------------------------------------------------------------
# 10. Global best is never lost
# ---------------------------------------------------------------------------

class TestGlobalBest:

    def test_global_best_never_lost(self, small_instance_4):
        problem, instance, folder = small_instance_4
        config = GAConfig(
            population_size=15,
            max_generations=20,
            random_seed=42,
            verbose=False,
        )
        result = run_ga(problem, instance, config, folder)

        # Global best should be <= every generation's best
        running_best = _INVALID_PENALTY
        for rec in result.history:
            if rec.best_fitness != _INVALID_PENALTY:
                running_best = min(running_best, rec.best_fitness)

        if running_best != _INVALID_PENALTY:
            assert result.best_individual.fitness_value <= running_best + 1e-9


# ---------------------------------------------------------------------------
# 11. Fitness history is recorded correctly
# ---------------------------------------------------------------------------

class TestFitnessHistory:

    def test_history_has_entries_for_every_generation(self, small_instance_4):
        problem, instance, folder = small_instance_4
        config = GAConfig(
            population_size=10,
            max_generations=5,
            random_seed=42,
            verbose=False,
        )
        result = run_ga(problem, instance, config, folder)
        # history[0] is gen 0 (initial), then gen 1..N
        assert len(result.history) >= 2  # At least initial + 1 generation
        assert result.history[0].generation == 0

    def test_history_csv_export(self, small_instance_4, tmp_path):
        problem, instance, folder = small_instance_4
        config = GAConfig(
            population_size=10,
            max_generations=3,
            random_seed=42,
            verbose=False,
        )
        result = run_ga(problem, instance, config, folder)
        csv_path = save_fitness_history(result.history, str(tmp_path / "history.csv"))
        assert csv_path.is_file()
        import csv
        with csv_path.open(encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) == len(result.history)


# ---------------------------------------------------------------------------
# 12. Termination conditions work
# ---------------------------------------------------------------------------

class TestTermination:

    def test_max_generations_terminates(self, small_instance_4):
        problem, instance, folder = small_instance_4
        config = GAConfig(
            population_size=10,
            max_generations=5,
            random_seed=42,
            verbose=False,
            early_stopping_patience=1000,
        )
        result = run_ga(problem, instance, config, folder)
        assert result.generations_run <= config.max_generations

    def test_early_stopping_terminates(self, small_instance_4):
        problem, instance, folder = small_instance_4
        config = GAConfig(
            population_size=10,
            max_generations=1000,
            early_stopping_patience=3,
            random_seed=42,
            verbose=False,
        )
        result = run_ga(problem, instance, config, folder)
        # Should stop well before 1000 generations
        assert result.generations_run < 1000


# ---------------------------------------------------------------------------
# 13. Execution time includes initialization
# ---------------------------------------------------------------------------

class TestExecutionTime:

    def test_execution_time_is_positive(self, small_instance_4):
        problem, instance, folder = small_instance_4
        config = GAConfig(
            population_size=10,
            max_generations=3,
            random_seed=42,
            verbose=False,
        )
        result = run_ga(problem, instance, config, folder)
        assert result.execution_time > 0


# ---------------------------------------------------------------------------
# 14. Final schedule is evaluated by the official fitness function
# ---------------------------------------------------------------------------

class TestOfficialEvaluation:

    def test_best_schedule_has_official_fitness(self, small_instance_4):
        problem, instance, folder = small_instance_4
        config = GAConfig(
            population_size=10,
            max_generations=5,
            random_seed=42,
            verbose=False,
        )
        result = run_ga(problem, instance, config, folder)
        # Evaluate best schedule with official fitness
        official = official_fitness(result.best_schedule, instance)
        assert official["status"] in ("valid", "invalid_candidate")

    def test_best_matches_official_validation(self, small_instance_8):
        problem, instance, folder = small_instance_8
        config = GAConfig(
            population_size=20,
            max_generations=10,
            random_seed=42,
            verbose=False,
        )
        result = run_ga(problem, instance, config, folder)
        hard = validate(result.best_schedule, instance)
        assert hard["status"] in ("valid", "invalid_candidate")


# ---------------------------------------------------------------------------
# Additional integration tests
# ---------------------------------------------------------------------------

class TestEvaluate:

    def test_evaluate_valid_chromosome(self, small_instance_4):
        problem, instance, folder = small_instance_4
        greedy = generate_greedy_individual(problem)
        if greedy is None:
            pytest.skip("Greedy baseline could not generate a schedule")
        ind = evaluate(greedy, instance)
        assert ind.fitness_result is not None
        assert ind.fitness_result["status"] == "valid"
        assert ind.fitness_value != _INVALID_PENALTY

    def test_evaluate_empty_chromosome(self, small_instance_4):
        _, instance, _ = small_instance_4
        ind = evaluate([], instance)
        # Empty schedule should still be evaluable (with H1 violations)
        assert ind.fitness_result is not None


class TestIndividualComparison:

    def test_feasible_beats_infeasible(self):
        feasible = Individual(chromosome=[], fitness_value=0.5, feasible=True,
                              fitness_result={"status": "valid"})
        infeasible = Individual(chromosome=[], fitness_value=0.1, feasible=False,
                                fitness_result={"status": "valid"})
        assert feasible < infeasible

    def test_lower_fitness_wins_among_feasible(self):
        a = Individual(chromosome=[], fitness_value=0.3, feasible=True,
                       fitness_result={"status": "valid"})
        b = Individual(chromosome=[], fitness_value=0.5, feasible=True,
                       fitness_result={"status": "valid"})
        assert a < b

    def test_valid_beats_invalid(self):
        valid = Individual(chromosome=[], fitness_value=1000.0, feasible=False,
                           fitness_result={"status": "valid"})
        invalid = Individual(chromosome=[], fitness_value=_INVALID_PENALTY, feasible=False,
                             fitness_result={"status": "invalid_candidate"})
        assert valid < invalid
