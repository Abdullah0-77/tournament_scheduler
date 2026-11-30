

from __future__ import annotations

import copy
import csv
import math
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from data_loader import load_dataset
from greedy_baseline import generate_greedy_schedule
from problem_model import build_problem, create_match_dictionary
from scheduling import fitness as official_fitness
from scheduling import load_instance, validate
from scheduling.export import experiment_row, export_experiment_results

# Configration

@dataclass
class GAConfig:

    population_size: int = 100
    num_elites: int = 2
    max_generations: int = 200
    tournament_size: int = 3
    crossover_prob: float = 0.8
    mutation_prob: float = 0.1
    early_stopping_patience: int = 50
    random_seed: int = 42
    verbose: bool = True


# ---------------------------------------------------------------------------
# Individual wrapper
# ---------------------------------------------------------------------------

# Fitness value used as a penalty for structurally invalid candidates so
# they always sort worse than any valid candidate.
_INVALID_PENALTY = float("inf")


@dataclass
class Individual:

    chromosome: List[Dict[str, Any]]
    fitness_result: Optional[Dict[str, Any]] = None
    fitness_value: float = _INVALID_PENALTY
    feasible: bool = False

    def __lt__(self, other: "Individual") -> bool:
        return _compare_individuals(self, other) < 0

    def __le__(self, other: "Individual") -> bool:
        return _compare_individuals(self, other) <= 0


def _compare_individuals(a: Individual, b: Individual) -> int:

    a_valid = a.fitness_result is not None and a.fitness_result.get("status") != "invalid_candidate"
    b_valid = b.fitness_result is not None and b.fitness_result.get("status") != "invalid_candidate"

    # Invalid candidates always lose
    if a_valid and not b_valid:
        return -1
    if not a_valid and b_valid:
        return 1
    if not a_valid and not b_valid:
        return 0

    # Feasible beats infeasible
    if a.feasible and not b.feasible:
        return -1
    if not a.feasible and b.feasible:
        return 1

    # Both feasible or both infeasible: compare fitness (lower is better)
    if a.fitness_value < b.fitness_value:
        return -1
    if a.fitness_value > b.fitness_value:
        return 1
    return 0



def evaluate(chromosome: List[Dict[str, Any]], instance) -> Individual:
    result = official_fitness(chromosome, instance)
    status = result.get("status", "invalid_candidate")

    if status == "invalid_candidate" or result.get("fitness") is None:
        return Individual(
            chromosome=chromosome,
            fitness_result=result,
            fitness_value=_INVALID_PENALTY,
            feasible=False,
        )

    return Individual(
        chromosome=chromosome,
        fitness_result=result,
        fitness_value=float(result["fitness"]),
        feasible=bool(result.get("feasible", False)),
    )


# ---------------------------------------------------------------------------
# Population Initialization
# ---------------------------------------------------------------------------

def _build_match_lookup(problem: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {m["match_id"]: m for m in problem["matches"]}


def _get_round_dates(problem: Dict[str, Any], instance) -> Dict[int, List[str]]:

    if instance.round_dates_fixed and instance.round_dates:
        return {
            round_id: sorted(d.isoformat() for d in allowed)
            for round_id, allowed in instance.round_dates.items()
        }
    # All dates allowed
    all_dates = problem["dates"]
    round_ids = {m["round"] for m in problem["matches"] if m.get("round")}
    return {r: list(all_dates) for r in round_ids}


def _random_assignment(match: Dict[str, Any], problem: Dict[str, Any],
                       round_dates: Dict[int, List[str]]) -> Dict[str, Any]:
    round_id = match.get("round") or match.get("round_id")
    dates = round_dates.get(round_id, problem["dates"])
    if not dates:
        dates = problem["dates"]

    date = random.choice(dates)
    slot = random.choice(problem["slots"])
    venue = random.choice(problem["venues"])

    return create_match_dictionary(match, round_id, date, slot["slot_id"], venue["venue_id"])


def _smart_random_assignment(match: Dict[str, Any], problem: Dict[str, Any],
                             round_dates: Dict[int, List[str]]) -> Dict[str, Any]:
    round_id = match.get("round") or match.get("round_id")
    dates = round_dates.get(round_id, problem["dates"])
    if not dates:
        dates = problem["dates"]

    # Shuffle to randomize
    shuffled_dates = list(dates)
    random.shuffle(shuffled_dates)

    slots = list(problem["slots"])
    venues = list(problem["venues"])

    for date in shuffled_dates:
        random.shuffle(slots)
        for slot in slots:
            sid = slot["slot_id"]
            # Check team availability
            ta_ok = (problem["team_availability"].get((match["team_a"], date, sid), False) and
                     problem["team_availability"].get((match["team_b"], date, sid), False))
            if not ta_ok:
                continue
            random.shuffle(venues)
            for venue in venues:
                vid = venue["venue_id"]
                if problem["venue_availability"].get((vid, date, sid), False):
                    return create_match_dictionary(match, round_id, date, sid, vid)

    # Fallback: fully random
    return _random_assignment(match, problem, round_dates)


def generate_random_individual(problem: Dict[str, Any],
                               round_dates: Dict[int, List[str]],
                               smart: bool = True) -> List[Dict[str, Any]]:
    chromosome = []
    for match in problem["matches"]:
        if smart:
            gene = _smart_random_assignment(match, problem, round_dates)
        else:
            gene = _random_assignment(match, problem, round_dates)
        chromosome.append(gene)
    return chromosome


def generate_greedy_individual(problem: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    try:
        schedule = generate_greedy_schedule(problem)
        return schedule  # May be None if greedy fails
    except Exception:
        return None


def generate_mutated_individual(base: List[Dict[str, Any]], problem: Dict[str, Any],
                                round_dates: Dict[int, List[str]],
                                mutation_rate: float = 0.3) -> List[Dict[str, Any]]:
    chromosome = copy.deepcopy(base)
    match_lookup = _build_match_lookup(problem)

    for gene in chromosome:
        if random.random() < mutation_rate:
            match = match_lookup.get(gene["match_id"], gene)
            new_gene = _smart_random_assignment(match, problem, round_dates)
            gene["date"] = new_gene["date"]
            gene["slot_id"] = new_gene["slot_id"]
            gene["venue_id"] = new_gene["venue_id"]

    return chromosome


def _load_reference_schedule(dataset_folder: str) -> Optional[List[Dict[str, Any]]]:
    path = Path(dataset_folder) / "feasible_schedule.csv"
    if not path.is_file():
        return None
    try:
        rows = []
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                entry = {
                    "match_id": row["match_id"],
                    "team_a": row["team_a"],
                    "team_b": row["team_b"],
                    "round": int(row.get("round", row.get("round_id", 0))),
                    "date": row["date"],
                    "slot_id": row["slot_id"],
                    "venue_id": row["venue_id"],
                }
                rows.append(entry)
        return rows if rows else None
    except Exception:
        return None


def initialize_population(problem: Dict[str, Any], instance,
                          config: GAConfig,
                          dataset_folder: str = "dataset") -> List[Individual]:
    """Create the initial population using a hybrid strategy."""
    population: List[Individual] = []
    seen_hashes: set = set()
    round_dates = _get_round_dates(problem, instance)

    def _chrom_hash(chrom: List[Dict[str, Any]]) -> int:
        return hash(tuple(
            (g["match_id"], g.get("date"), g.get("slot_id"), g.get("venue_id"))
            for g in sorted(chrom, key=lambda x: x["match_id"])
        ))

    def _add(chrom: Optional[List[Dict[str, Any]]]) -> bool:
        if chrom is None:
            return False
        h = _chrom_hash(chrom)
        if h in seen_hashes:
            return False
        seen_hashes.add(h)
        ind = evaluate(chrom, instance)
        population.append(ind)
        return True

    # 1. Reference schedule as a seed (if available)
    ref = _load_reference_schedule(dataset_folder)
    if ref is not None:
        _add(ref)

    # 2. Greedy baseline
    greedy = generate_greedy_individual(problem)
    _add(greedy)

    # 3. Mutated copies of the best available schedule
    seed_schedule = greedy or ref
    if seed_schedule is not None:
        # Create mutated variants of the seed
        num_mutated = min(config.population_size // 4, 25)
        for i in range(num_mutated):
            rate = 0.1 + 0.5 * (i / max(num_mutated - 1, 1))
            mutated = generate_mutated_individual(seed_schedule, problem, round_dates, rate)
            _add(mutated)

    # 4. Smart random individuals (availability-aware)
    while len(population) < config.population_size:
        smart = random.random() < 0.7
        chrom = generate_random_individual(problem, round_dates, smart=smart)
        _add(chrom)

    # Ensure exact population size
    while len(population) > config.population_size:
        population.pop()

    return population


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

def tournament_selection(population: List[Individual], k: int = 3) -> Individual:
    """Select one individual via tournament selection (lower fitness wins)."""
    candidates = random.sample(population, min(k, len(population)))
    return min(candidates)


# ---------------------------------------------------------------------------
# Crossover
# ---------------------------------------------------------------------------

def _round_based_crossover(parent_a: List[Dict[str, Any]],
                           parent_b: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Round-based crossover: for each round, take assignments from one parent.

    This preserves match identity and round membership naturally.
    """
    # Group genes by round
    rounds_a: Dict[int, List[Dict[str, Any]]] = {}
    for gene in parent_a:
        r = gene.get("round", 0)
        rounds_a.setdefault(r, []).append(gene)

    rounds_b: Dict[int, List[Dict[str, Any]]] = {}
    for gene in parent_b:
        r = gene.get("round", 0)
        rounds_b.setdefault(r, []).append(gene)

    # All rounds present
    all_rounds = sorted(set(rounds_a) | set(rounds_b))

    offspring = []
    for r in all_rounds:
        # Randomly choose from parent_a or parent_b for this round
        if random.random() < 0.5 and r in rounds_a:
            source = rounds_a[r]
        elif r in rounds_b:
            source = rounds_b[r]
        else:
            source = rounds_a.get(r, [])

        for gene in source:
            offspring.append(copy.deepcopy(gene))

    return offspring


def _uniform_crossover(parent_a: List[Dict[str, Any]],
                       parent_b: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Uniform crossover: for each match, pick assignment from one parent.

    Matches are aligned by match_id to preserve identity.
    """
    lookup_b = {g["match_id"]: g for g in parent_b}
    offspring = []

    for gene_a in parent_a:
        mid = gene_a["match_id"]
        gene_b = lookup_b.get(mid)

        if gene_b is not None and random.random() < 0.5:
            offspring.append(copy.deepcopy(gene_b))
        else:
            offspring.append(copy.deepcopy(gene_a))

    return offspring


def crossover(parent_a: Individual, parent_b: Individual,
              prob: float = 0.8) -> List[Dict[str, Any]]:
    """Apply crossover with a given probability. Returns offspring chromosome."""
    if random.random() > prob:
        # No crossover: return a copy of the better parent
        if parent_a <= parent_b:
            return copy.deepcopy(parent_a.chromosome)
        return copy.deepcopy(parent_b.chromosome)

    # Choose crossover strategy
    if random.random() < 0.5:
        return _round_based_crossover(parent_a.chromosome, parent_b.chromosome)
    return _uniform_crossover(parent_a.chromosome, parent_b.chromosome)


# ---------------------------------------------------------------------------
# Mutation
# ---------------------------------------------------------------------------

def mutate(chromosome: List[Dict[str, Any]], problem: Dict[str, Any],
           round_dates: Dict[int, List[str]],
           prob: float = 0.1) -> List[Dict[str, Any]]:
    """Apply mutation to a chromosome (operates on a copy)."""
    mutated = copy.deepcopy(chromosome)
    match_lookup = _build_match_lookup(problem)

    for gene in mutated:
        if random.random() >= prob:
            continue

        mutation_type = random.choice(["date", "slot", "venue", "slot_venue", "reassign"])

        round_id = gene.get("round", 0)
        dates = round_dates.get(round_id, problem["dates"])
        if not dates:
            dates = problem["dates"]

        if mutation_type == "date":
            gene["date"] = random.choice(dates)

        elif mutation_type == "slot":
            gene["slot_id"] = random.choice(problem["slots"])["slot_id"]

        elif mutation_type == "venue":
            gene["venue_id"] = random.choice(problem["venues"])["venue_id"]

        elif mutation_type == "slot_venue":
            gene["slot_id"] = random.choice(problem["slots"])["slot_id"]
            gene["venue_id"] = random.choice(problem["venues"])["venue_id"]

        elif mutation_type == "reassign":
            match = match_lookup.get(gene["match_id"], gene)
            new_gene = _smart_random_assignment(match, problem, round_dates)
            gene["date"] = new_gene["date"]
            gene["slot_id"] = new_gene["slot_id"]
            gene["venue_id"] = new_gene["venue_id"]

    # Swap mutation: swap time/venue between two matches in the same round
    if random.random() < prob and len(mutated) >= 2:
        i, j = random.sample(range(len(mutated)), 2)
        if mutated[i].get("round") == mutated[j].get("round"):
            mutated[i]["slot_id"], mutated[j]["slot_id"] = mutated[j]["slot_id"], mutated[i]["slot_id"]
            mutated[i]["venue_id"], mutated[j]["venue_id"] = mutated[j]["venue_id"], mutated[i]["venue_id"]

    return mutated


# ---------------------------------------------------------------------------
# Repair
# ---------------------------------------------------------------------------

def repair(chromosome: List[Dict[str, Any]], problem: Dict[str, Any],
           instance, round_dates: Dict[int, List[str]]) -> List[Dict[str, Any]]:
    """Attempt to repair a chromosome to make it structurally valid.

    Repairs:
      1. Remove duplicate match assignments (keep first).
      2. Add missing matches with smart random assignments.
      3. Fix round membership to match the instance's fixed rounds.
    """
    match_lookup = _build_match_lookup(problem)
    expected_ids = set(match_lookup.keys())

    # Remove duplicates (keep first occurrence)
    seen: set = set()
    unique_genes: List[Dict[str, Any]] = []
    for gene in chromosome:
        mid = gene["match_id"]
        if mid not in seen and mid in expected_ids:
            seen.add(mid)
            unique_genes.append(gene)

    # Restore missing matches
    missing = expected_ids - seen
    for mid in missing:
        match = match_lookup[mid]
        gene = _smart_random_assignment(match, problem, round_dates)
        unique_genes.append(gene)

    # Ensure correct round membership (preserve fixed rounds)
    if instance.fixed_rounds:
        for gene in unique_genes:
            mid = gene["match_id"]
            if mid in instance.matches:
                expected_round = instance.matches[mid].round_id
                if expected_round is not None:
                    gene["round"] = expected_round

    # Ensure round dates are respected
    if instance.round_dates_fixed and instance.round_dates:
        for gene in unique_genes:
            round_id = gene.get("round")
            if round_id and round_id in instance.round_dates:
                allowed = {d.isoformat() for d in instance.round_dates[round_id]}
                if str(gene.get("date", "")) not in allowed:
                    gene["date"] = random.choice(sorted(allowed))

    return unique_genes


# ---------------------------------------------------------------------------
# Fitness History Tracking
# ---------------------------------------------------------------------------

@dataclass
class GenerationRecord:
    """Stats for a single generation."""

    generation: int = 0
    best_fitness: float = _INVALID_PENALTY
    avg_fitness: float = _INVALID_PENALTY
    worst_fitness: float = _INVALID_PENALTY
    best_feasible_fitness: Optional[float] = None
    num_feasible: int = 0
    num_infeasible: int = 0
    best_hard_violations: Optional[int] = None
    best_soft_penalty: Optional[float] = None


def _compute_generation_stats(population: List[Individual], gen: int) -> GenerationRecord:
    """Compute statistics for the current generation."""
    valid = [ind for ind in population
             if ind.fitness_result and ind.fitness_result.get("status") != "invalid_candidate"
             and ind.fitness_value != _INVALID_PENALTY]

    feasible = [ind for ind in valid if ind.feasible]
    infeasible_count = len(population) - len(feasible)

    if not valid:
        return GenerationRecord(
            generation=gen,
            num_feasible=len(feasible),
            num_infeasible=infeasible_count,
        )

    fitness_values = [ind.fitness_value for ind in valid]

    best_ind = min(valid)
    best_hv = best_ind.fitness_result.get("hard_violations") if best_ind.fitness_result else None
    best_sp = best_ind.fitness_result.get("soft_penalty") if best_ind.fitness_result else None

    best_feasible_fitness = min((ind.fitness_value for ind in feasible), default=None)

    return GenerationRecord(
        generation=gen,
        best_fitness=min(fitness_values),
        avg_fitness=sum(fitness_values) / len(fitness_values),
        worst_fitness=max(fitness_values),
        best_feasible_fitness=best_feasible_fitness,
        num_feasible=len(feasible),
        num_infeasible=infeasible_count,
        best_hard_violations=best_hv,
        best_soft_penalty=best_sp,
    )


# ---------------------------------------------------------------------------
# Main GA Loop
# ---------------------------------------------------------------------------

@dataclass
class GAResult:
    """Container for the full GA run result."""

    best_individual: Individual
    best_schedule: List[Dict[str, Any]]
    history: List[GenerationRecord]
    generations_run: int = 0
    execution_time: float = 0.0
    config: GAConfig = field(default_factory=GAConfig)


def run_ga(problem: Dict[str, Any], instance,
           config: GAConfig = GAConfig(),
           dataset_folder: str = "dataset") -> GAResult:
    """Execute the full Genetic Algorithm.

    Parameters
    ----------
    problem : dict
        The problem model from ``build_problem(load_dataset(folder))``.
    instance : Instance
        The official scheduling instance from ``load_instance(folder)``.
    config : GAConfig
        Tuneable hyper-parameters.
    dataset_folder : str
        Path to the dataset folder (for loading the reference schedule).

    Returns
    -------
    GAResult
        Best schedule, fitness history, and run statistics.
    """
    random.seed(config.random_seed)
    round_dates = _get_round_dates(problem, instance)
    history: List[GenerationRecord] = []

    start_time = time.perf_counter()

    # ---- 1. Initialize population ----
    if config.verbose:
        print(f"[GA] Initializing population (size={config.population_size})...")

    population = initialize_population(problem, instance, config, dataset_folder)

    # ---- 2. Track global best ----
    global_best = min(population)
    global_best = Individual(
        chromosome=copy.deepcopy(global_best.chromosome),
        fitness_result=copy.deepcopy(global_best.fitness_result),
        fitness_value=global_best.fitness_value,
        feasible=global_best.feasible,
    )

    # Record initial stats
    gen_stats = _compute_generation_stats(population, 0)
    history.append(gen_stats)
    if config.verbose:
        _print_gen(gen_stats)

    # ---- 3. Evolution loop ----
    stagnation_counter = 0
    best_so_far = global_best.fitness_value

    for gen in range(1, config.max_generations + 1):
        # Sort population
        population.sort()

        # Elitism: keep best num_elites
        elites = []
        for ind in population[:config.num_elites]:
            elites.append(Individual(
                chromosome=copy.deepcopy(ind.chromosome),
                fitness_result=copy.deepcopy(ind.fitness_result),
                fitness_value=ind.fitness_value,
                feasible=ind.feasible,
            ))

        # Generate offspring
        num_offspring = config.population_size - config.num_elites
        offspring: List[Individual] = []

        while len(offspring) < num_offspring:
            # Selection
            parent_a = tournament_selection(population, config.tournament_size)
            parent_b = tournament_selection(population, config.tournament_size)

            # Crossover
            child_chrom = crossover(parent_a, parent_b, config.crossover_prob)

            # Mutation
            child_chrom = mutate(child_chrom, problem, round_dates, config.mutation_prob)

            # Repair
            child_chrom = repair(child_chrom, problem, instance, round_dates)

            # Evaluate
            child = evaluate(child_chrom, instance)
            offspring.append(child)

        # Build next generation
        population = elites + offspring[:num_offspring]

        # Update global best
        gen_best = min(population)
        if gen_best < global_best:
            global_best = Individual(
                chromosome=copy.deepcopy(gen_best.chromosome),
                fitness_result=copy.deepcopy(gen_best.fitness_result),
                fitness_value=gen_best.fitness_value,
                feasible=gen_best.feasible,
            )

        # Record stats
        gen_stats = _compute_generation_stats(population, gen)
        history.append(gen_stats)
        if config.verbose and gen % 10 == 0:
            _print_gen(gen_stats)

        # Early stopping check
        if global_best.fitness_value < best_so_far:
            best_so_far = global_best.fitness_value
            stagnation_counter = 0
        else:
            stagnation_counter += 1

        if stagnation_counter >= config.early_stopping_patience:
            if config.verbose:
                print(f"[GA] Early stopping at generation {gen} "
                      f"(no improvement for {config.early_stopping_patience} generations)")
            break

    end_time = time.perf_counter()
    execution_time = end_time - start_time

    if config.verbose:
        print(f"\n[GA] Completed in {execution_time:.2f}s over {gen} generations")
        print(f"[GA] Best fitness: {global_best.fitness_value}")
        print(f"[GA] Feasible: {global_best.feasible}")
        if global_best.fitness_result:
            fr = global_best.fitness_result
            print(f"[GA] Hard violations: {fr.get('hard_violations')}")
            print(f"[GA] Soft penalty: {fr.get('soft_penalty')}")
            print(f"[GA] S1={fr.get('S1')}, S2={fr.get('S2')}, S3={fr.get('S3')}")

    return GAResult(
        best_individual=global_best,
        best_schedule=global_best.chromosome,
        history=history,
        generations_run=gen,
        execution_time=execution_time,
        config=config,
    )


def _print_gen(stats: GenerationRecord) -> None:
    feas = f"feasible={stats.num_feasible}/{stats.num_feasible + stats.num_infeasible}"
    best = f"best={stats.best_fitness:.6f}" if stats.best_fitness != _INVALID_PENALTY else "best=INF"
    avg = f"avg={stats.avg_fitness:.6f}" if stats.avg_fitness != _INVALID_PENALTY else "avg=INF"
    print(f"  Gen {stats.generation:>4d}: {best}  {avg}  {feas}")


# ---------------------------------------------------------------------------
# History Export
# ---------------------------------------------------------------------------

def save_fitness_history(history: List[GenerationRecord],
                         output_path: str = "outputs/ga_fitness_history.csv") -> Path:
    """Save the fitness history to CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "generation", "best_fitness", "avg_fitness", "worst_fitness",
            "best_feasible_fitness", "num_feasible", "num_infeasible",
            "best_hard_violations", "best_soft_penalty",
        ])
        for rec in history:
            writer.writerow([
                rec.generation,
                rec.best_fitness if rec.best_fitness != _INVALID_PENALTY else "",
                rec.avg_fitness if rec.avg_fitness != _INVALID_PENALTY else "",
                rec.worst_fitness if rec.worst_fitness != _INVALID_PENALTY else "",
                rec.best_feasible_fitness if rec.best_feasible_fitness is not None else "",
                rec.num_feasible,
                rec.num_infeasible,
                rec.best_hard_violations if rec.best_hard_violations is not None else "",
                rec.best_soft_penalty if rec.best_soft_penalty is not None else "",
            ])

    return path


def plot_fitness_history(history: List[GenerationRecord],
                         output_path: str = "outputs/ga_fitness_evolution.png") -> Optional[Path]:
    """Generate and save a fitness evolution plot."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[GA] matplotlib not available; skipping plot generation.")
        return None

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    gens = [r.generation for r in history]
    best = [r.best_fitness if r.best_fitness != _INVALID_PENALTY else None for r in history]
    avg = [r.avg_fitness if r.avg_fitness != _INVALID_PENALTY else None for r in history]

    # Filter out None values
    valid_gens_best = [g for g, b in zip(gens, best) if b is not None]
    valid_best = [b for b in best if b is not None]
    valid_gens_avg = [g for g, a in zip(gens, avg) if a is not None]
    valid_avg = [a for a in avg if a is not None]

    fig, ax = plt.subplots(figsize=(12, 6))
    if valid_best:
        ax.plot(valid_gens_best, valid_best, label="Best Fitness", color="blue", linewidth=2)
    if valid_avg:
        ax.plot(valid_gens_avg, valid_avg, label="Average Fitness", color="orange", linewidth=1, alpha=0.7)

    ax.set_xlabel("Generation", fontsize=12)
    ax.set_ylabel("Fitness (lower is better)", fontsize=12)
    ax.set_title("GA Fitness Evolution", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(path), dpi=150)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Schedule Export
# ---------------------------------------------------------------------------

def save_schedule(schedule: List[Dict[str, Any]],
                  output_path: str = "outputs/ga_best_schedule.csv") -> Path:
    """Save a schedule to CSV."""
    import pandas as pd

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(schedule).to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# Experiment Runner
# ---------------------------------------------------------------------------

def run_experiment(dataset_folder: str, instance_id: str, config: GAConfig,
                   output_dir: str = "outputs") -> Dict[str, Any]:
    """Run a single GA experiment on a dataset."""
    if config.verbose:
        print(f"\n{'='*60}")
        print(f"[GA EXPERIMENT] Instance: {instance_id}")
        print(f"{'='*60}")

    # Load data
    data = load_dataset(dataset_folder)
    instance = load_instance(dataset_folder)
    problem = build_problem(data)

    num_teams = len(problem["teams"])
    num_matches = len(problem["matches"])

    if config.verbose:
        print(f"  Teams: {num_teams} | Matches: {num_matches}")

    # Run GA
    result = run_ga(problem, instance, config, dataset_folder)

    # Save outputs
    prefix = f"ga_{instance_id}"
    history_path = save_fitness_history(result.history,
                                        f"{output_dir}/{prefix}_fitness_history.csv")
    plot_path = plot_fitness_history(result.history,
                                     f"{output_dir}/{prefix}_fitness_evolution.png")

    if result.best_individual.feasible:
        save_schedule(result.best_schedule, f"{output_dir}/{prefix}_best_schedule.csv")

    # Build experiment result row
    best = result.best_individual
    fr = best.fitness_result or {}

    exp_result = {
        "instance_id": instance_id,
        "num_teams": num_teams,
        "num_matches": num_matches,
        "algorithm": "GeneticAlgorithm",
        "seed": config.random_seed,
        "population_size": config.population_size,
        "crossover_prob": config.crossover_prob,
        "mutation_prob": config.mutation_prob,
        "generations_run": result.generations_run,
        "feasible": best.feasible,
        "best_fitness": best.fitness_value if best.fitness_value != _INVALID_PENALTY else None,
        "best_feasible_fitness": None,
        "hard_violations": fr.get("hard_violations"),
        "soft_penalty": fr.get("soft_penalty"),
        "S1": fr.get("S1"),
        "S2": fr.get("S2"),
        "S3": fr.get("S3"),
        "execution_time": result.execution_time,
    }

    # Find best feasible fitness
    feasible_records = [r for r in result.history if r.best_feasible_fitness is not None]
    if feasible_records:
        exp_result["best_feasible_fitness"] = min(r.best_feasible_fitness for r in feasible_records)

    # Export using official exporter if the result is valid
    if fr.get("status") == "valid":
        try:
            hard_report = validate(best.chromosome, instance)
            scored = official_fitness(best.chromosome, instance)
            params = {
                "population_size": config.population_size,
                "crossover_prob": config.crossover_prob,
                "mutation_prob": config.mutation_prob,
                "max_generations": config.max_generations,
                "tournament_size": config.tournament_size,
                "early_stopping_patience": config.early_stopping_patience,
            }
            official_row = experiment_row(
                instance_id, "GeneticAlgorithm", config.random_seed,
                params, hard_report, scored, result.execution_time,
            )
            exp_result["official_row"] = official_row
        except Exception as e:
            if config.verbose:
                print(f"[GA] Warning: Could not create official experiment row: {e}")

    return exp_result


def run_all_experiments(output_dir: str = "outputs",
                        seeds: Optional[List[int]] = None,
                        config_overrides: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Run experiments on all available benchmark instances.

    Generates 8- and 12-team benchmarks if they don't exist,
    then runs the GA on 8-, 12-, and 18-team instances.
    """
    from dataset_generator import generate_instance

    if seeds is None:
        seeds = [42, 123, 456]

    overrides = config_overrides or {}

    # Ensure benchmark datasets exist
    benchmarks = [
        {"folder": "dataset_8", "id": "8_teams", "num_teams": 8, "num_venues": 4,
         "num_days": 15, "pop_size": 60, "max_gen": 150},
        {"folder": "dataset_12", "id": "12_teams", "num_teams": 12, "num_venues": 6,
         "num_days": 23, "pop_size": 80, "max_gen": 150},
        {"folder": "dataset", "id": "18_teams", "num_teams": 18, "num_venues": 6,
         "num_days": 33, "pop_size": 100, "max_gen": 200},
    ]

    for bm in benchmarks:
        if bm["folder"] != "dataset" and not Path(bm["folder"]).is_dir():
            print(f"\n[GA] Generating {bm['id']} benchmark dataset...")
            generate_instance(
                bm["folder"],
                num_teams=bm["num_teams"],
                num_venues=bm["num_venues"],
                num_slots=4,
                num_days=bm["num_days"],
                start_date="2027-01-01",
            )

    all_results: List[Dict[str, Any]] = []
    official_rows: List[Dict[str, Any]] = []

    for bm in benchmarks:
        for seed in seeds:
            cfg = GAConfig(
                population_size=overrides.get("population_size", bm["pop_size"]),
                max_generations=overrides.get("max_generations", bm["max_gen"]),
                random_seed=seed,
                crossover_prob=overrides.get("crossover_prob", 0.8),
                mutation_prob=overrides.get("mutation_prob", 0.1),
                tournament_size=overrides.get("tournament_size", 3),
                early_stopping_patience=overrides.get("early_stopping_patience", 50),
                verbose=overrides.get("verbose", True),
            )

            result = run_experiment(bm["folder"], f"{bm['id']}_seed{seed}", cfg, output_dir)
            all_results.append(result)

            if "official_row" in result:
                official_rows.append(result["official_row"])

    # Export all official results
    if official_rows:
        try:
            export_path = export_experiment_results(
                official_rows, Path(output_dir) / "ga_experiment_results.csv"
            )
            print(f"\n[GA] Official experiment results exported to: {export_path}")
        except Exception as e:
            print(f"[GA] Warning: Could not export official results: {e}")

    # Export summary CSV
    _save_experiment_summary(all_results, Path(output_dir) / "ga_experiment_summary.csv")

    return all_results


def _save_experiment_summary(results: List[Dict[str, Any]], path: Path) -> None:
    """Save a summary of all experiments."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "instance_id", "num_teams", "num_matches", "algorithm", "seed",
        "population_size", "crossover_prob", "mutation_prob",
        "generations_run", "feasible", "best_fitness", "best_feasible_fitness",
        "hard_violations", "soft_penalty", "S1", "S2", "S3", "execution_time",
    ]

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    print(f"[GA] Experiment summary saved to: {path}")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the GA on the default 18-team benchmark."""
    print("\n" + "=" * 60)
    print("GENETIC ALGORITHM – TOURNAMENT SCHEDULING")
    print("=" * 60)

    dataset_folder = "dataset"

    print("\n1. Loading dataset...")
    data = load_dataset(dataset_folder)
    instance = load_instance(dataset_folder)
    problem = build_problem(data)

    print(f"   Teams: {len(problem['teams'])} | Matches: {len(problem['matches'])} | "
          f"Venues: {len(problem['venues'])} | Slots: {len(problem['slots'])} | "
          f"Dates: {len(problem['dates'])}")

    config = GAConfig(
        population_size=100,
        max_generations=200,
        random_seed=42,
    )

    print(f"\n2. Running GA (pop={config.population_size}, gens={config.max_generations})...")
    result = run_ga(problem, instance, config, dataset_folder)

    print(f"\n3. Saving results...")
    save_fitness_history(result.history, "outputs/ga_fitness_history.csv")
    plot_fitness_history(result.history, "outputs/ga_fitness_evolution.png")

    if result.best_individual.feasible:
        save_schedule(result.best_schedule, "outputs/ga_best_schedule.csv")
        print("   Feasible schedule saved.")
    else:
        save_schedule(result.best_schedule, "outputs/ga_best_schedule.csv")
        print("   Best schedule saved (not feasible).")

    # Official validation
    print(f"\n4. Official validation of best schedule...")
    hard_report = validate(result.best_schedule, instance)
    scored = official_fitness(result.best_schedule, instance)

    if hard_report.get("status") == "invalid_candidate":
        print(f"   Invalid candidate: {hard_report.get('errors')}")
    elif hard_report.get("feasible"):
        print(f"   FEASIBLE schedule found!")
        print(f"   Fitness: {scored['fitness']:.6f}")
        print(f"   Soft penalty: {scored['soft_penalty']:.6f}")
        print(f"   S1={scored['S1']:.4f} | S2={scored['S2']:.4f} | S3={scored['S3']:.4f}")
    else:
        counts = ", ".join(f"H{i}={hard_report.get(f'H{i}', '?')}" for i in range(1, 7))
        print(f"   NOT feasible. H_total={hard_report.get('H_total')} ({counts})")
        if scored.get("fitness") is not None:
            print(f"   Fitness: {scored['fitness']:.6f}")

    print(f"\n   Execution time: {result.execution_time:.2f}s")
    print(f"   Generations: {result.generations_run}")


if __name__ == "__main__":
    main()
