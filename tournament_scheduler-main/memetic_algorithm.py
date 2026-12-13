"""
Memetic Algorithm (MA) = Genetic Algorithm + Local Search.

Everything except the local-search step is REUSED from 
``genetic_algorithm.py`` (initialization, tournament selection, crossover,
mutation, repair, elitism, early stopping, history, plots, saving) and from
 ``scheduling`` package (official validate / fitness / export).

The only difference from ``run_ga`` is the local-search phase, applied to the
population right after the offspring are created and scored:

    1. elites                         (the best ``num_elites`` individuals)
    2. every other FEASIBLE individual, best first
    3. the best ``ls_top_infeasible`` of the remaining (infeasible) ones

until the per-generation evaluation budget ``ls_evals_per_generation`` is
spent.  The improved individual replaces the original one (Lamarckian MA).
An individual whose local search converged is not searched again unless it
changes.

Run:  python run_ma_experiments.py
"""

from __future__ import annotations

import copy
import csv
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from data_loader import load_dataset, resolve_dataset_folder, resolve_dataset_path
from problem_model import build_problem
from scheduling import fitness as official_fitness
from scheduling import load_instance, validate
from scheduling.export import experiment_row, export_experiment_results

# --- reused from  GA 
from genetic_algorithm import (
    GAConfig,
    GAResult,
    Individual,
    _INVALID_PENALTY,
    _compute_generation_stats,
    _get_round_dates,
    _print_gen,
    crossover,
    evaluate,
    initialize_population,
    mutate,
    repair,
    save_fitness_history,
    save_schedule,
    tournament_selection,
)
from local_search import LSConfig, LSStats, NeighborhoodContext, local_search

_NO_REFERENCE_FOLDER = "__no_reference_schedule__"   # makes the GA's init skip feasible_schedule.csv


# Configuration / result containers


@dataclass
class MAConfig(GAConfig):
    """GA hyper-parameters (inherited) + local-search hyper-parameters."""

    ls_strategy: str = "first"            # "first" or "best" improvement
    ls_max_evals: int = 150               # evaluation budget per individual
    ls_patience: int = 60                 # first improvement: consecutive failures to stop
    ls_best_sample_size: int = 25         # best improvement: neighbours per step
    ls_evals_per_generation: int = 600    # global LS budget per generation
    ls_top_infeasible: int = 5            # how many infeasible individuals get LS
    ls_on_initial_population: bool = True
    use_reference_seed: bool = True       # same as the GA's initial population (fair comparison)
    max_time_seconds: Optional[float] = None   # optional wall-clock cap

    def ls_config(self) -> LSConfig:
        return LSConfig(strategy=self.ls_strategy, max_evals=self.ls_max_evals,
                        patience=self.ls_patience, best_sample_size=self.ls_best_sample_size)


@dataclass
class MAResult(GAResult):
    ls_history: List[Dict[str, Any]] = field(default_factory=list)
    total_evaluations: int = 0
    ls_evaluations: int = 0
    ls_improvements: int = 0
    ls_calls: int = 0



# Local-search phase

def _chrom_key(chrom: List[Dict[str, Any]]) -> int:
    return hash(tuple((g["match_id"], g.get("date"), g.get("slot_id"), g.get("venue_id"))
                      for g in sorted(chrom, key=lambda x: x["match_id"])))


def _is_valid(ind: Individual) -> bool:
    return (ind.fitness_result is not None
            and ind.fitness_result.get("status") != "invalid_candidate"
            and ind.fitness_value != _INVALID_PENALTY)


def local_search_phase(population: List[Individual], ctx: NeighborhoodContext,
                       config: MAConfig, converged_cache: Dict[int, bool]
                       ) -> Tuple[List[Individual], LSStats]:
    """Apply LS to: elites -> other feasible (best first) -> best K infeasible."""
    ls_cfg = config.ls_config()
    total = LSStats()
    budget = config.ls_evals_per_generation

    order = sorted(range(len(population)), key=lambda i: population[i])
    elite_idx = order[:config.num_elites]
    feasible_idx = [i for i in order[config.num_elites:] if _is_valid(population[i]) and population[i].feasible]
    infeasible_idx = [i for i in order[config.num_elites:] if _is_valid(population[i]) and not population[i].feasible]
    queue = [i for i in elite_idx if _is_valid(population[i])] + feasible_idx + infeasible_idx[:config.ls_top_infeasible]

    for i in queue:
        if budget <= 0:
            break
        ind = population[i]
        key = _chrom_key(ind.chromosome)
        if converged_cache.get(key):
            continue                                   # already a local optimum
        improved, st = local_search(ind, ctx, ls_cfg, max_evals=min(ls_cfg.max_evals, budget))
        budget -= st.evaluations
        total.merge(st)
        if improved is not ind:
            population[i] = improved
        if st.converged:
            converged_cache[_chrom_key(population[i].chromosome)] = True
            converged_cache[key] = True
    return population, total


def _clone(ind: Individual) -> Individual:
    return Individual(chromosome=copy.deepcopy(ind.chromosome),
                      fitness_result=copy.deepcopy(ind.fitness_result),
                      fitness_value=ind.fitness_value, feasible=ind.feasible)


# ---------------------------------------------------------------------------
# Main MA loop (same structure as run_ga + LS phase)
# ---------------------------------------------------------------------------

def run_ma(problem: Dict[str, Any], instance, config: MAConfig = MAConfig(),
           dataset_folder: str | Path | None = None) -> MAResult:
    random.seed(config.random_seed)
    round_dates = _get_round_dates(problem, instance)
    ctx = NeighborhoodContext(problem, instance, round_dates)
    history = []
    ls_history: List[Dict[str, Any]] = []
    converged_cache: Dict[int, bool] = {}
    ls_total = LSStats()
    offspring_evals = 0
    start = time.perf_counter()

    # ---- 1. initial population (GA's hybrid initialization)
    if config.verbose:
        print(f"[MA] Initializing population (size={config.population_size}, "
              f"LS={config.ls_strategy}, budget/gen={config.ls_evals_per_generation})...")
    population = initialize_population(
        problem, instance, config,
        dataset_folder if config.use_reference_seed else _NO_REFERENCE_FOLDER)
    init_evals = len(population)

    # ---- 2. local search on the initial population ----
    if config.ls_on_initial_population:
        population, st = local_search_phase(population, ctx, config, converged_cache)
        ls_total.merge(st)
        ls_history.append({"generation": 0, "ls_calls": st.calls,
                           "ls_evaluations": st.evaluations, "ls_improvements": st.improvements})

    global_best = _clone(min(population))
    history.append(_compute_generation_stats(population, 0))
    if config.verbose:
        _print_gen(history[-1])

    # ---- 3. evolution loop ----
    best_so_far = global_best.fitness_value
    stagnation = 0
    gen = 0
    for gen in range(1, config.max_generations + 1):
        if config.max_time_seconds and time.perf_counter() - start > config.max_time_seconds:
            if config.verbose:
                print(f"[MA] Time limit reached at generation {gen - 1}")
            gen -= 1
            break

        population.sort()
        elites = [_clone(ind) for ind in population[:config.num_elites]]

        num_offspring = config.population_size - config.num_elites
        offspring: List[Individual] = []
        while len(offspring) < num_offspring:
            parent_a = tournament_selection(population, config.tournament_size)
            parent_b = tournament_selection(population, config.tournament_size)
            child = crossover(parent_a, parent_b, config.crossover_prob)
            child = mutate(child, problem, round_dates, config.mutation_prob)
            child = repair(child, problem, instance, round_dates)
            offspring.append(evaluate(child, instance))
        offspring_evals += num_offspring
        population = elites + offspring[:num_offspring]

        # ---- local search (the memetic step) ----
        population, st = local_search_phase(population, ctx, config, converged_cache)
        ls_total.merge(st)
        ls_history.append({"generation": gen, "ls_calls": st.calls,
                           "ls_evaluations": st.evaluations, "ls_improvements": st.improvements})

        gen_best = min(population)
        if gen_best < global_best:
            global_best = _clone(gen_best)

        history.append(_compute_generation_stats(population, gen))
        if config.verbose and gen % 10 == 0:
            _print_gen(history[-1])
            print(f"        LS: calls={st.calls} evals={st.evaluations} improvements={st.improvements}")

        if global_best.fitness_value < best_so_far:
            best_so_far = global_best.fitness_value
            stagnation = 0
        else:
            stagnation += 1
        if stagnation >= config.early_stopping_patience:
            if config.verbose:
                print(f"[MA] Early stopping at generation {gen} "
                      f"(no improvement for {config.early_stopping_patience} generations)")
            break

    elapsed = time.perf_counter() - start
    if config.verbose:
        fr = global_best.fitness_result or {}
        print(f"\n[MA] Completed in {elapsed:.2f}s over {gen} generations")
        print(f"[MA] Best fitness: {global_best.fitness_value} | feasible: {global_best.feasible}")
        print(f"[MA] S1={fr.get('S1')}, S2={fr.get('S2')}, S3={fr.get('S3')}")
        print(f"[MA] LS evaluations: {ls_total.evaluations} | improvements: {ls_total.improvements}")

    return MAResult(
        best_individual=global_best, best_schedule=global_best.chromosome,
        history=history, generations_run=gen, execution_time=elapsed, config=config,
        ls_history=ls_history,
        total_evaluations=init_evals + offspring_evals + ls_total.evaluations,
        ls_evaluations=ls_total.evaluations, ls_improvements=ls_total.improvements,
        ls_calls=ls_total.calls,
    )


# Plot (own title; otherwise same style as the GA plot)


def plot_ma_history(history, output_path: str) -> Optional[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    gens = [r.generation for r in history]
    best = [r.best_fitness if r.best_fitness != _INVALID_PENALTY else None for r in history]
    avg = [r.avg_fitness if r.avg_fitness != _INVALID_PENALTY else None for r in history]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    a1.plot([g for g, b in zip(gens, best) if b is not None], [b for b in best if b is not None],
            color="green", linewidth=2, label="Best Fitness")
    a1.set_ylabel("Best fitness (lower is better)")
    a1.set_title("MA Fitness Evolution")
    a1.legend()
    a1.grid(True, alpha=0.3)
    a2.plot([g for g, a in zip(gens, avg) if a is not None], [a for a in avg if a is not None],
            color="orange", linewidth=1, label="Average Fitness")
    a2.set_xlabel("Generation")
    a2.set_ylabel("Average fitness")
    a2.legend()
    a2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(path), dpi=150)
    plt.close(fig)
    return path



# Experiments (same instances / seeds / columns as the GA experiments)


ALGORITHM_NAME = "MemeticAlgorithm"


def run_ma_experiment(dataset_folder: str, instance_id: str, config: MAConfig,
                      output_dir: str = "outputs", save_per_run: bool = False) -> Dict[str, Any]:
    dataset_folder = resolve_dataset_folder(dataset_folder)
    if config.verbose:
        print(f"\n{'=' * 60}\n[MA EXPERIMENT] Instance: {instance_id}\n{'=' * 60}")
    data = load_dataset(dataset_folder)
    instance = load_instance(dataset_folder)
    problem = build_problem(data)
    num_teams, num_matches = len(problem["teams"]), len(problem["matches"])

    result = run_ma(problem, instance, config, dataset_folder)

    if save_per_run:                       # optional: one set of files per (instance, seed)
        prefix = f"ma_{instance_id}"
        save_fitness_history(result.history, f"{output_dir}/{prefix}_fitness_history.csv")
        plot_ma_history(result.history, f"{output_dir}/{prefix}_fitness_evolution.png")
        if result.best_individual.feasible:
            save_schedule(result.best_schedule, f"{output_dir}/{prefix}_best_schedule.csv")

    best = result.best_individual
    fr = best.fitness_result or {}
    row: Dict[str, Any] = {
        "instance_id": instance_id, "num_teams": num_teams, "num_matches": num_matches,
        "algorithm": ALGORITHM_NAME, "seed": config.random_seed,
        "population_size": config.population_size,
        "crossover_prob": config.crossover_prob, "mutation_prob": config.mutation_prob,
        "ls_strategy": config.ls_strategy, "ls_max_evals": config.ls_max_evals,
        "ls_evals_per_generation": config.ls_evals_per_generation,
        "generations_run": result.generations_run, "feasible": best.feasible,
        "best_fitness": best.fitness_value if best.fitness_value != _INVALID_PENALTY else None,
        "hard_violations": fr.get("hard_violations"), "soft_penalty": fr.get("soft_penalty"),
        "S1": fr.get("S1"), "S2": fr.get("S2"), "S3": fr.get("S3"),
        "total_evaluations": result.total_evaluations,
        "ls_evaluations": result.ls_evaluations, "ls_improvements": result.ls_improvements,
        "execution_time": result.execution_time,
        # kept in memory only (not written to the summary csv)
        "_history": result.history, "_schedule": result.best_schedule,
    }
    if fr.get("status") == "valid":
        params = {
            "population_size": config.population_size, "crossover_prob": config.crossover_prob,
            "mutation_prob": config.mutation_prob, "max_generations": config.max_generations,
            "tournament_size": config.tournament_size,
            "early_stopping_patience": config.early_stopping_patience,
            "ls_strategy": config.ls_strategy, "ls_max_evals": config.ls_max_evals,
            "ls_patience": config.ls_patience, "ls_best_sample_size": config.ls_best_sample_size,
            "ls_evals_per_generation": config.ls_evals_per_generation,
            "ls_top_infeasible": config.ls_top_infeasible,
            "use_reference_seed": config.use_reference_seed,
        }
        row["official_row"] = experiment_row(
            instance_id, ALGORITHM_NAME, config.random_seed, params,
            validate(best.chromosome, instance), official_fitness(best.chromosome, instance),
            result.execution_time)
    return row


BENCHMARKS = [
    {"folder": "dataset_8", "id": "8_teams", "num_teams": 8, "num_venues": 4,
     "num_days": 15, "pop_size": 60, "max_gen": 150},
    {"folder": "dataset_12", "id": "12_teams", "num_teams": 12, "num_venues": 6,
     "num_days": 23, "pop_size": 80, "max_gen": 150},
    {"folder": "dataset", "id": "18_teams", "num_teams": 18, "num_venues": 6,
     "num_days": 33, "pop_size": 100, "max_gen": 200},
]

SUMMARY_COLUMNS = [
    "instance_id", "num_teams", "num_matches", "algorithm", "seed", "population_size",
    "crossover_prob", "mutation_prob", "ls_strategy", "ls_max_evals", "ls_evals_per_generation",
    "generations_run", "feasible", "best_fitness", "hard_violations", "soft_penalty",
    "S1", "S2", "S3", "total_evaluations", "ls_evaluations", "ls_improvements", "execution_time",
]


def run_all_ma_experiments(output_dir: str = "outputs", seeds: Optional[List[int]] = None,
                           config_overrides: Optional[Dict[str, Any]] = None,
                           instances: Optional[List[str]] = None,
                           tag: str = "", save_per_run: bool = False) -> List[Dict[str, Any]]:
    """Run the MA on the 8/12/18-team benchmarks with the same seeds as the GA.

    ``instances`` (e.g. ["8_teams"]) restricts which benchmarks run; ``tag``
    is appended to the output file names (e.g. "_best" for a variant run).
    """
    from dataset_generator import generate_instance

    seeds = seeds or [42, 123, 456]
    overrides = config_overrides or {}
    all_results: List[Dict[str, Any]] = []
    official_rows: List[Dict[str, Any]] = []

    for bm in BENCHMARKS:
        dataset_path = resolve_dataset_path(bm["folder"])
        if instances and bm["id"] not in instances:
            continue
        if bm["folder"] != "dataset" and not dataset_path.is_dir():
            print(f"\n[MA] Generating {bm['id']} benchmark dataset...")
            generate_instance(str(dataset_path), num_teams=bm["num_teams"], num_venues=bm["num_venues"],
                              num_slots=4, num_days=bm["num_days"], start_date="2027-01-01")
        for seed in seeds:
            kwargs = dict(overrides)
            kwargs.setdefault("population_size", bm["pop_size"])
            kwargs.setdefault("max_generations", bm["max_gen"])
            kwargs["random_seed"] = seed
            cfg = MAConfig(**kwargs)
            res = run_ma_experiment(str(dataset_path), f"{bm['id']}_seed{seed}{tag}", cfg,
                                    output_dir, save_per_run)
            all_results.append(res)
            if "official_row" in res:
                official_rows.append(res["official_row"])

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Same style as the GA's outputs: ONE set of fixed-name files
    # (ma_best_schedule.csv, ma_fitness_history.csv, ma_fitness_evolution.png)
    # for the best feasible run of the main benchmark (18 teams if it was run).
    pool = [r for r in all_results if r["instance_id"].startswith("18_teams")] or all_results
    pool = [r for r in pool if r["feasible"] and r["best_fitness"] is not None]
    if pool:
        top = min(pool, key=lambda r: r["best_fitness"])
        save_fitness_history(top["_history"], out / f"ma_fitness_history{tag}.csv")
        plot_ma_history(top["_history"], str(out / f"ma_fitness_evolution{tag}.png"))
        save_schedule(top["_schedule"], out / f"ma_best_schedule{tag}.csv")
        print(f"[MA] Main files saved from best run: {top['instance_id']} "
              f"(fitness {top['best_fitness']:.6f})")

    if official_rows:
        p = export_experiment_results(official_rows, out / f"ma_experiment_results{tag}.csv")
        print(f"\n[MA] Official experiment results exported to: {p}")
    with (out / f"ma_experiment_summary{tag}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_results)
    print(f"[MA] Summary saved to: {out / f'ma_experiment_summary{tag}.csv'}")
    return all_results
