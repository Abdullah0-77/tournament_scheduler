"""
Unit tests for the Genetic Algorithm module.

Tests use small generated instances (4 and 8 teams) to run quickly.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest

from dataset_generator import generate_instance
from data_loader import load_dataset
from problem_model import build_problem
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
