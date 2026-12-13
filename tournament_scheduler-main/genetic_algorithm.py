from __future__ import annotations

import copy
import csv
import math
import os
import random
import time
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date as _Date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from data_loader import (
    DEFAULT_DATASET_DIR,
    load_dataset,
    resolve_dataset_folder,
    resolve_dataset_path,
)
from greedy_baseline import generate_greedy_schedule
from problem_model import build_problem, create_match_dictionary
from scheduling import fitness as official_fitness
from scheduling import load_instance, validate
from scheduling.export import experiment_row, export_experiment_results
from scheduling.schedule import match_interval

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
    max_matches_per_team_per_day: Optional[int] = None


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

    def hard_total(individual: Individual) -> int:
        result = individual.fitness_result or {}
        application = result.get("application_constraints") or {}
        return int(result.get("H_total", result.get("hard_violations", 0)) or 0) + int(
            application.get("violation_count", 0) or 0
        )

    a_hard_total = hard_total(a)
    b_hard_total = hard_total(b)
    if a_hard_total < b_hard_total:
        return -1
    if a_hard_total > b_hard_total:
        return 1

    # Both feasible or both infeasible: compare fitness (lower is better)
    if a.fitness_value < b.fitness_value:
        return -1
    if a.fitness_value > b.fitness_value:
        return 1
    return 0



def _daily_limit_report(
    chromosome: List[Dict[str, Any]],
    max_matches_per_team_per_day: Optional[int],
) -> Dict[str, Any]:
    if max_matches_per_team_per_day is None:
        return {
            "enabled": False,
            "limit": None,
            "maximum_observed": 0,
            "violation_count": 0,
        }

    counts: Dict[Tuple[str, str], int] = defaultdict(int)
    for gene in chromosome:
        if not isinstance(gene, dict):
            continue
        day = str(gene.get("date"))
        for team in (gene.get("team_a"), gene.get("team_b")):
            if team is not None:
                counts[(str(team), day)] += 1

    maximum = max(counts.values(), default=0)
    violations = sum(
        max(0, count - max_matches_per_team_per_day)
        for count in counts.values()
    )
    return {
        "enabled": True,
        "limit": max_matches_per_team_per_day,
        "maximum_observed": maximum,
        "violation_count": violations,
    }


def _daily_limit_lower_bound(
    problem: Dict[str, Any],
    round_dates: Dict[int, List[str]],
    max_matches_per_team_per_day: int,
) -> int:
    team_match_counts: Dict[str, int] = defaultdict(int)
    team_allowed_dates: Dict[str, set] = defaultdict(set)
    for match in problem["matches"]:
        round_id = match.get("round", match.get("round_id"))
        allowed_dates = round_dates.get(round_id, problem["dates"])
        for team in (match["team_a"], match["team_b"]):
            team_match_counts[team] += 1
            team_allowed_dates[team].update(str(day) for day in allowed_dates)

    return sum(
        max(0, count - max_matches_per_team_per_day * len(team_allowed_dates[team]))
        for team, count in team_match_counts.items()
    )


def evaluate(
    chromosome: List[Dict[str, Any]],
    instance,
    max_matches_per_team_per_day: Optional[int] = None,
) -> Individual:
    result = dict(official_fitness(chromosome, instance))
    application_constraints = _daily_limit_report(
        chromosome, max_matches_per_team_per_day
    )
    result["application_constraints"] = application_constraints
    status = result.get("status", "invalid_candidate")

    if status == "invalid_candidate" or result.get("fitness") is None:
        return Individual(
            chromosome=chromosome,
            fitness_result=result,
            fitness_value=_INVALID_PENALTY,
            feasible=False,
        )

    feasible = bool(result.get("feasible", False)) and (
        application_constraints["violation_count"] == 0
    )
    return Individual(
        chromosome=chromosome,
        fitness_result=result,
        fitness_value=float(result["fitness"]),
        feasible=feasible,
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


def _load_reference_schedule(dataset_folder: str | Path | None) -> Optional[List[Dict[str, Any]]]:
    path = resolve_dataset_path(dataset_folder) / "feasible_schedule.csv"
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
                          dataset_folder: str | Path | None = None,
                          max_matches_per_team_per_day: Optional[int] = None,
                          ) -> List[Individual]:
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
        if max_matches_per_team_per_day is not None:
            chrom = repair(
                chrom, problem, instance, round_dates,
                max_matches_per_team_per_day,
            )
        h = _chrom_hash(chrom)
        if h in seen_hashes:
            return False
        seen_hashes.add(h)
        ind = evaluate(chrom, instance, max_matches_per_team_per_day)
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

_MAX_REPAIR_EVALUATIONS = 40000
_MAX_COORDINATED_REPAIR_EVALUATIONS = 2000
_MAX_NEUTRAL_PLACEMENTS_PER_MATCH = 12


def _interval_for(date_value: Any, slot_id: Any, instance, cache: Dict[Any, Any]):
    """(start, end) datetimes for a (date, slot) pair, cached; ``None`` if invalid."""
    key = (str(date_value), slot_id)
    if key not in cache:
        try:
            cache[key] = match_interval(_Date.fromisoformat(key[0]), key[1], instance)
        except Exception:
            cache[key] = None
    return cache[key]


class _IntervalIndex:
    """Sorted interval view over the *other* matches of a team or venue.

    Mirrors the ordering used by the official validator
    (:func:`scheduling.schedule.group_schedule`, sorted by
    ``(start, end, match_id)``) and answers, in ``O(log n)``:

    * ``overlap``        – how many indexed intervals overlap a candidate
      interval (this is the per-match contribution to H2/H3);
    * ``rest_insertion`` – the net change in minimum-rest violations (H6) when
      the candidate interval is inserted into (or removed from) the index.
    """

    __slots__ = ("starts", "ends", "keys")

    def __init__(self, entries: List[Tuple[Any, Any, str]]) -> None:
        entries.sort()
        self.keys = entries
        self.starts = [entry[0] for entry in entries]
        self.ends = sorted(entry[1] for entry in entries)

    def _neighbours(self, interval, match_id):
        position = bisect_left(self.keys, (interval[0], interval[1], match_id))
        previous = self.keys[position - 1] if position else None
        following = self.keys[position] if position < len(self.keys) else None
        return previous, following

    def overlap(self, interval) -> int:
        if interval is None or not self.keys:
            return 0
        start, end = interval
        return bisect_left(self.starts, end) - bisect_right(self.ends, start)

    def rest_insertion(self, interval, match_id: str, rest_seconds: float) -> int:
        """Net change in H6 when ``interval``'s match occupies this position."""
        if interval is None or not self.keys:
            return 0
        previous, following = self._neighbours(interval, match_id)
        count = 0
        if previous is not None and (interval[0] - previous[1]).total_seconds() < rest_seconds:
            count += 1
        if following is not None and (following[0] - interval[1]).total_seconds() < rest_seconds:
            count += 1
        if (previous is not None and following is not None
                and (following[0] - previous[1]).total_seconds() < rest_seconds):
            count -= 1
        return count


def _candidate_placements(gene: Dict[str, Any], problem: Dict[str, Any],
                          round_dates: Dict[int, List[str]]) -> List[Tuple[str, str, str]]:
    """(date, slot_id, venue_id) options for a gene, same-date options first."""
    round_id = gene.get("round")
    allowed = round_dates[round_id] if round_id in round_dates else problem["dates"]
    current = str(gene.get("date"))
    slots = [s["slot_id"] for s in problem["slots"]]
    venues = [v["venue_id"] for v in problem["venues"]]

    def _expand(date_group: List[str]) -> List[Tuple[str, str, str]]:
        pairs = [(d, s) for d in date_group for s in slots]
        random.shuffle(pairs)
        out: List[Tuple[str, str, str]] = []
        for day, slot in pairs:
            shuffled = list(venues)
            random.shuffle(shuffled)
            for venue in shuffled:
                out.append((day, slot, venue))
        return out

    same_date = [str(d) for d in allowed if str(d) == current]
    other_dates = [str(d) for d in allowed if str(d) != current]
    return _expand(same_date) + _expand(other_dates)


def _repair_hard_constraints(genes: List[Dict[str, Any]], problem: Dict[str, Any],
                             instance, round_dates: Dict[int, List[str]],
                             max_passes: Optional[int] = None,
                             max_matches_per_team_per_day: Optional[int] = None,
                             ) -> List[Dict[str, Any]]:
    """Resolve H2 (team clashes), H3 (venue clashes), H4/H5 (availability) and
    H6 (minimum rest) by relocating offending matches.

    Incremental scores narrow the candidate search, but the official validator
    decides whether a relocation is accepted. The hard-violation vector must
    improve monotonically, so repair cannot trade one hard constraint for
    another.
    """
    if not genes:
        return genes

    current_report = validate(genes, instance)
    if current_report["status"] != "valid":
        return genes
    current_daily = _daily_limit_report(genes, max_matches_per_team_per_day)
    daily_lower_bound = (
        _daily_limit_lower_bound(
            problem, round_dates, max_matches_per_team_per_day
        )
        if max_matches_per_team_per_day is not None else 0
    )

    team_rest = {team_id: team.minimum_rest_hours for team_id, team in instance.teams.items()}
    team_availability = problem["team_availability"]
    venue_availability = problem["venue_availability"]
    cache: Dict[Any, Any] = {}

    team_matches: Dict[str, set] = defaultdict(set)
    venue_matches: Dict[str, set] = defaultdict(set)
    team_day_matches: Dict[Tuple[str, str], set] = defaultdict(set)
    for index, gene in enumerate(genes):
        team_matches[gene["team_a"]].add(index)
        team_matches[gene["team_b"]].add(index)
        venue_matches[gene["venue_id"]].add(index)
        for team in (gene["team_a"], gene["team_b"]):
            team_day_matches[(team, str(gene["date"]))].add(index)

    def _others(members: set, index: int) -> _IntervalIndex:
        """Sorted interval index of a group's matches, excluding ``index``."""
        entries = []
        for j in members:
            if j == index:
                continue
            gene = genes[j]
            interval = _interval_for(gene["date"], gene["slot_id"], instance, cache)
            if interval is not None:
                entries.append((interval[0], interval[1], gene["match_id"]))
        return _IntervalIndex(entries)

    def _load(index: int, interval, other_a: _IntervalIndex,
              other_b: _IntervalIndex, other_v: _IntervalIndex) -> int:
        """How many hard violations involve this gene at its current placement."""
        if interval is None:
            return 1
        gene = genes[index]
        day, slot, match_id = str(gene["date"]), gene["slot_id"], gene["match_id"]
        total = 0
        for team in (gene["team_a"], gene["team_b"]):
            if not team_availability.get((team, day, slot), False):
                total += 1
        if not venue_availability.get((gene["venue_id"], day, slot), False):
            total += 1
        for team, other in ((gene["team_a"], other_a), (gene["team_b"], other_b)):
            rest_seconds = team_rest.get(team, 0.0) * 3600.0
            total += other.overlap(interval)
            total += max(other.rest_insertion(interval, match_id, rest_seconds), 0)
            if (max_matches_per_team_per_day is not None
                    and len(team_day_matches[(team, day)]) > max_matches_per_team_per_day):
                total += 1
        total += other_v.overlap(interval)
        return total

    def _delta(index: int, new_date: str, new_slot: str, new_venue: str,
               old_interval, new_interval, other_a: _IntervalIndex,
               other_b: _IntervalIndex, venue_index: Dict[str, _IntervalIndex],
               old_venue: str) -> int:
        """Estimate the hard-violation delta for this placement."""
        if new_interval is None:
            return 1
        gene = genes[index]
        old_date, old_slot = str(gene["date"]), gene["slot_id"]
        match_id = gene["match_id"]

        delta = 0
        for team in (gene["team_a"], gene["team_b"]):
            old_ok = 1 if team_availability.get((team, old_date, old_slot), False) else 0
            new_ok = 1 if team_availability.get((team, new_date, new_slot), False) else 0
            delta += old_ok - new_ok
        old_ok = 1 if venue_availability.get((old_venue, old_date, old_slot), False) else 0
        new_ok = 1 if venue_availability.get((new_venue, new_date, new_slot), False) else 0
        delta += old_ok - new_ok

        for team, other in ((gene["team_a"], other_a), (gene["team_b"], other_b)):
            rest_seconds = team_rest.get(team, 0.0) * 3600.0
            delta += other.overlap(new_interval) - other.overlap(old_interval)
            delta += (other.rest_insertion(new_interval, match_id, rest_seconds)
                      - other.rest_insertion(old_interval, match_id, rest_seconds))

        new_venue_index = venue_index.get(new_venue)
        old_venue_index = venue_index.get(old_venue)
        if new_venue_index is not None:
            delta += new_venue_index.overlap(new_interval)
        if old_venue_index is not None:
            delta -= old_venue_index.overlap(old_interval)
        if max_matches_per_team_per_day is not None and old_date != new_date:
            for team in (gene["team_a"], gene["team_b"]):
                old_count = len(team_day_matches[(team, old_date)])
                new_count = len(team_day_matches[(team, new_date)])
                delta += max(0, new_count + 1 - max_matches_per_team_per_day)
                delta -= max(0, new_count - max_matches_per_team_per_day)
                delta += max(0, old_count - 1 - max_matches_per_team_per_day)
                delta -= max(0, old_count - max_matches_per_team_per_day)
        return delta

    def _non_worsening(report: Dict[str, Any], baseline: Dict[str, Any],
                       daily: Dict[str, Any], baseline_daily: Dict[str, Any]) -> bool:
        return (report["status"] == "valid"
                and all(report[f"H{i}"] <= baseline[f"H{i}"] for i in range(1, 7))
                and report["H6_shortfall_hours"] <= baseline["H6_shortfall_hours"]
                and daily["violation_count"] <= baseline_daily["violation_count"])

    def _strict_improvement(report: Dict[str, Any], baseline: Dict[str, Any],
                            daily: Dict[str, Any], baseline_daily: Dict[str, Any]) -> bool:
        return (_non_worsening(report, baseline, daily, baseline_daily)
                and report["H_total"] + daily["violation_count"]
                < baseline["H_total"] + baseline_daily["violation_count"])

    def _commit(candidate: List[Dict[str, Any]], indices: Tuple[int, ...],
                report: Dict[str, Any], daily: Dict[str, Any]) -> None:
        nonlocal current_report, current_daily
        for index in indices:
            old_gene = genes[index]
            new_gene = candidate[index]
            old_venue = genes[index]["venue_id"]
            new_venue = candidate[index]["venue_id"]
            if str(old_gene["date"]) != str(new_gene["date"]):
                for team in (old_gene["team_a"], old_gene["team_b"]):
                    team_day_matches[(team, str(old_gene["date"]))].discard(index)
                    team_day_matches[(team, str(new_gene["date"]))].add(index)
            genes[index] = candidate[index]
            if old_venue != new_venue:
                venue_matches[old_venue].discard(index)
                venue_matches[new_venue].add(index)
        current_report = report
        current_daily = daily

    def _try_coordinated_relocation() -> bool:
        """Try one neutral move followed by a related improving move."""
        nonlocal budget
        evaluation_limit = min(budget, _MAX_COORDINATED_REPAIR_EVALUATIONS)
        evaluations = 0
        conflicted: List[int] = []
        for index, gene in enumerate(genes):
            interval = _interval_for(gene["date"], gene["slot_id"], instance, cache)
            other_a = _others(team_matches[gene["team_a"]], index)
            other_b = _others(team_matches[gene["team_b"]], index)
            other_v = _others(venue_matches.get(gene["venue_id"], set()), index)
            if _load(index, interval, other_a, other_b, other_v) > 0:
                conflicted.append(index)
        random.shuffle(conflicted)

        for first_index in conflicted:
            first_gene = genes[first_index]
            related = [
                index for index, gene in enumerate(genes)
                if index != first_index
                and ({first_gene["team_a"], first_gene["team_b"]}
                     & {gene["team_a"], gene["team_b"]}
                     or first_gene["venue_id"] == gene["venue_id"])
            ]
            random.shuffle(related)
            first_options = 0
            for first_date, first_slot, first_venue in _candidate_placements(
                    first_gene, problem, round_dates):
                if (first_date == str(first_gene["date"])
                        and first_slot == first_gene["slot_id"]
                        and first_venue == first_gene["venue_id"]):
                    continue
                if evaluations >= evaluation_limit:
                    return False
                evaluations += 1
                budget -= 1
                first_options += 1
                first_candidate = copy.deepcopy(genes)
                first_candidate[first_index]["date"] = first_date
                first_candidate[first_index]["slot_id"] = first_slot
                first_candidate[first_index]["venue_id"] = first_venue
                first_report = validate(first_candidate, instance)
                first_daily = _daily_limit_report(
                    first_candidate, max_matches_per_team_per_day
                )

                if _strict_improvement(
                        first_report, current_report, first_daily, current_daily):
                    _commit(first_candidate, (first_index,), first_report, first_daily)
                    return True
                if (first_report["H_total"] + first_daily["violation_count"]
                        != current_report["H_total"] + current_daily["violation_count"]
                        or not _non_worsening(
                            first_report, current_report, first_daily, current_daily)):
                    if first_options >= _MAX_NEUTRAL_PLACEMENTS_PER_MATCH:
                        break
                    continue

                for second_index in related:
                    second_gene = first_candidate[second_index]
                    second_options = 0
                    for second_date, second_slot, second_venue in _candidate_placements(
                            second_gene, problem, round_dates):
                        if (second_date == str(second_gene["date"])
                                and second_slot == second_gene["slot_id"]
                                and second_venue == second_gene["venue_id"]):
                            continue
                        if evaluations >= evaluation_limit:
                            return False
                        evaluations += 1
                        budget -= 1
                        second_options += 1
                        combined = copy.deepcopy(first_candidate)
                        combined[second_index]["date"] = second_date
                        combined[second_index]["slot_id"] = second_slot
                        combined[second_index]["venue_id"] = second_venue
                        combined_report = validate(combined, instance)
                        combined_daily = _daily_limit_report(
                            combined, max_matches_per_team_per_day
                        )
                        if (_strict_improvement(
                                combined_report, current_report,
                                combined_daily, current_daily)
                                and _strict_improvement(
                                    combined_report, first_report,
                                    combined_daily, first_daily)):
                            _commit(
                                combined, (first_index, second_index),
                                combined_report, combined_daily
                            )
                            return True
                        if second_options >= _MAX_NEUTRAL_PLACEMENTS_PER_MATCH:
                            break
                if first_options >= _MAX_NEUTRAL_PLACEMENTS_PER_MATCH:
                    break
        return False

    budget = _MAX_REPAIR_EVALUATIONS
    passes = 0
    while budget > 0 and (max_passes is None or passes < max_passes):
        if (current_report["H_total"] == 0
                and max_matches_per_team_per_day is not None
                and current_daily["violation_count"] == daily_lower_bound):
            break
        passes += 1
        moved = False
        coordination_reserve = min(
            _MAX_COORDINATED_REPAIR_EVALUATIONS, budget // 8
        )
        order = list(range(len(genes)))
        random.shuffle(order)
        for index in order:
            if budget <= coordination_reserve:
                break
            gene = genes[index]
            old_venue = gene["venue_id"]
            old_interval = _interval_for(gene["date"], gene["slot_id"], instance, cache)
            other_a = _others(team_matches[gene["team_a"]], index)
            other_b = _others(team_matches[gene["team_b"]], index)
            old_v_index = _others(venue_matches.get(old_venue, set()), index)
            if _load(index, old_interval, other_a, other_b, old_v_index) <= 0:
                continue
            venue_index = {vid: _others(members, index)
                           for vid, members in venue_matches.items()}
            for new_date, new_slot, new_venue in _candidate_placements(gene, problem, round_dates):
                if (new_date == str(gene["date"]) and new_slot == gene["slot_id"]
                        and new_venue == gene["venue_id"]):
                    continue
                if budget <= coordination_reserve:
                    break
                budget -= 1
                new_interval = _interval_for(new_date, new_slot, instance, cache)
                if new_interval is None or _delta(
                        index, new_date, new_slot, new_venue,
                        old_interval, new_interval,
                        other_a, other_b, venue_index, old_venue) >= 0:
                    continue

                candidate = copy.deepcopy(genes)
                candidate[index]["date"] = new_date
                candidate[index]["slot_id"] = new_slot
                candidate[index]["venue_id"] = new_venue
                candidate_report = validate(candidate, instance)
                candidate_daily = _daily_limit_report(
                    candidate, max_matches_per_team_per_day
                )
                if not _strict_improvement(
                        candidate_report, current_report,
                        candidate_daily, current_daily):
                    continue

                _commit(candidate, (index,), candidate_report, candidate_daily)
                moved = True
                break
        if not moved:
            moved = _try_coordinated_relocation()
        if not moved:
            break
    return genes


def repair(chromosome: List[Dict[str, Any]], problem: Dict[str, Any],
           instance, round_dates: Dict[int, List[str]],
           max_matches_per_team_per_day: Optional[int] = None) -> List[Dict[str, Any]]:

    match_lookup = _build_match_lookup(problem)
    expected_ids = list(match_lookup.keys())
    expected_set = set(expected_ids)

    # --- Stage 1: structural validity -------------------------------------
    source = chromosome if isinstance(chromosome, (list, tuple)) else []
    original_report = validate(source, instance)
    completion_budget = _MAX_REPAIR_EVALUATIONS
    seen: set = set()
    genes: List[Dict[str, Any]] = []
    for gene in source:
        if not isinstance(gene, dict):
            continue
        mid = gene.get("match_id")
        if mid in expected_set and mid not in seen:
            seen.add(mid)
            match = match_lookup[mid]
            round_id = match.get("round", match.get("round_id"))
            if instance.fixed_rounds:
                round_id = instance.matches[mid].round_id
            allowed_dates = (round_dates[round_id] if round_id in round_dates
                             else problem["dates"])
            date_value = str(gene.get("date"))
            slot_id = gene.get("slot_id")
            venue_id = gene.get("venue_id")
            if (date_value not in {str(day) for day in allowed_dates}
                    or slot_id not in {slot["slot_id"] for slot in problem["slots"]}
                    or venue_id not in {venue["venue_id"] for venue in problem["venues"]}):
                normalized = _smart_random_assignment(match, problem, round_dates)
            else:
                normalized = create_match_dictionary(
                    match, round_id, date_value, slot_id, venue_id
                )
            genes.append(normalized)

    for mid in expected_ids:
        if mid in seen:
            continue
        match = match_lookup[mid]
        if original_report["status"] != "valid":
            genes.append(_smart_random_assignment(match, problem, round_dates))
            seen.add(mid)
            continue

        partial_report = validate(genes, instance)
        original_daily = _daily_limit_report(
            source, max_matches_per_team_per_day
        )
        partial_daily = _daily_limit_report(
            genes, max_matches_per_team_per_day
        )
        template = _smart_random_assignment(match, problem, round_dates)
        allowed_placements = _candidate_placements(template, problem, round_dates)
        completion = None
        for date_value, slot_id, venue_id in allowed_placements:
            if completion_budget <= 0:
                break
            completion_budget -= 1
            candidate = copy.deepcopy(genes)
            candidate.append(create_match_dictionary(
                match, template.get("round"), date_value, slot_id, venue_id
            ))
            candidate_report = validate(candidate, instance)
            candidate_daily = _daily_limit_report(
                candidate, max_matches_per_team_per_day
            )
            if candidate_report["status"] != "valid":
                continue
            if candidate_report["H1"] >= partial_report["H1"]:
                continue
            if any(candidate_report[f"H{i}"] > min(
                    original_report[f"H{i}"], partial_report[f"H{i}"])
                   for i in range(2, 7)):
                continue
            if candidate_report["H6_shortfall_hours"] > min(
                    original_report["H6_shortfall_hours"],
                    partial_report["H6_shortfall_hours"]):
                continue
            if candidate_daily["violation_count"] > min(
                    original_daily["violation_count"],
                    partial_daily["violation_count"]):
                continue
            completion = candidate
            break
        if completion is None:
            reason = ("repair evaluation budget exhausted" if completion_budget <= 0
                      else "no safe placement exists")
            raise ValueError(
                f"Unable to restore missing match {mid!r}: {reason} without "
                "increasing existing hard-constraint violations"
            )
        genes = completion
        seen.add(mid)

    if instance.fixed_rounds:
        for gene in genes:
            match = instance.matches.get(gene["match_id"])
            if match is not None and match.round_id is not None:
                gene["round"] = match.round_id

    if instance.round_dates_fixed and instance.round_dates:
        for gene in genes:
            allowed = instance.round_dates.get(gene.get("round"))
            if not allowed:
                continue
            allowed_iso = {d.isoformat() for d in allowed}
            if str(gene.get("date")) not in allowed_iso:
                gene["date"] = random.choice(sorted(allowed_iso))

    # An invalid official report has no comparable H1-H6 baseline. Keep the
    # structurally normalized result for diagnosis, but do not relocate it.
    if validate(genes, instance)["status"] != "valid":
        return genes

    # --- Stage 2: hard-constraint feasibility -----------------------------
    return _repair_hard_constraints(
        genes, problem, instance, round_dates,
        max_matches_per_team_per_day=max_matches_per_team_per_day,
    )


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
           dataset_folder: str | Path | None = None) -> GAResult:
    """Execute the full Genetic Algorithm.

    Parameters
    ----------
    problem : dict
        The problem model from ``build_problem(load_dataset(folder))``.
    instance : Instance
        The official scheduling instance from ``load_instance(folder)``.
    config : GAConfig
        Tuneable hyper-parameters.
    dataset_folder : str | Path | None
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

    population = initialize_population(
        problem, instance, config, dataset_folder,
        config.max_matches_per_team_per_day,
    )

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
            child_chrom = repair(
                child_chrom, problem, instance, round_dates,
                config.max_matches_per_team_per_day,
            )

            # Evaluate
            child = evaluate(
                child_chrom, instance, config.max_matches_per_team_per_day
            )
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
    dataset_folder = resolve_dataset_folder(dataset_folder)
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
        dataset_path = resolve_dataset_path(bm["folder"])
        if bm["folder"] != "dataset" and not dataset_path.is_dir():
            print(f"\n[GA] Generating {bm['id']} benchmark dataset...")
            generate_instance(
                str(dataset_path),
                num_teams=bm["num_teams"],
                num_venues=bm["num_venues"],
                num_slots=4,
                num_days=bm["num_days"],
                start_date="2027-01-01",
            )

    all_results: List[Dict[str, Any]] = []
    official_rows: List[Dict[str, Any]] = []

    for bm in benchmarks:
        dataset_path = resolve_dataset_path(bm["folder"])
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

            result = run_experiment(str(dataset_path), f"{bm['id']}_seed{seed}", cfg, output_dir)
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

    dataset_folder = DEFAULT_DATASET_DIR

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
