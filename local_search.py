"""
Local search for the Memetic Algorithm (MA).

This module is the "meme" part of the MA.  It is built on top of the work of
the rest of the team and does NOT duplicate it:

  * scoring  -> ``genetic_algorithm.evaluate`` (wraps Maged's official
                ``scheduling.fitness``: F = 100*H + S)
  * ordering -> ``Individual.__lt__`` (invalid < infeasible < feasible, then
                lower fitness wins) - so a move that lowers H is accepted
                even when the schedule is still infeasible.
  * gene     -> Abdullah's gene dict:
                {match_id, team_a, team_b, round, date, slot_id, venue_id}
  * dates    -> Eyad's ``_get_round_dates`` (respects FIXED_ROUNDS /
                round_dates_fixed).

Neighbourhood operators (the three in the project plan):
  1. reassign_resource  - new slot/venue (optionally date) for ONE match
  2. swap_within_round  - swap slot/venue (or date/slot/venue) of two matches
                          that belong to the SAME round
  3. swap_rounds        - swap the dates of two whole rounds

The round label of a match is never changed, so FIXED_ROUNDS stays valid.

Strategies: "first" (First Improvement) and "best" (Best Improvement).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from genetic_algorithm import Individual, evaluate

Chromosome = List[Dict[str, Any]]



# Configuration / statistics


@dataclass
class LSConfig:
    strategy: str = "first"          # "first" or "best" improvement
    max_evals: int = 150             # evaluation budget per LS call
    patience: int = 60               # first-improvement: stop after N failures in a row
    best_sample_size: int = 25       # best-improvement: neighbours sampled per step
    # operator probabilities (normalised internally)
    p_reassign: float = 0.60
    p_swap_within_round: float = 0.30
    p_swap_rounds: float = 0.10
    # reassign_resource details
    p_change_date: float = 0.20      # chance a reassign also moves the date
    p_preference_bias: float = 0.50  # chance to pick a slot/venue a team prefers

    def __post_init__(self) -> None:
        if self.strategy not in ("first", "best"):
            raise ValueError("strategy must be 'first' or 'best'")


@dataclass
class LSStats:
    calls: int = 0
    evaluations: int = 0
    improvements: int = 0
    converged: bool = False          # stopped because no improving neighbour was found
    start_fitness: float = float("inf")
    end_fitness: float = float("inf")

    def merge(self, other: "LSStats") -> None:
        self.calls += other.calls
        self.evaluations += other.evaluations
        self.improvements += other.improvements



# Context (built once per run - cheap look-ups only)


class NeighborhoodContext:
    def __init__(self, problem: Dict[str, Any], instance,
                 round_dates: Dict[int, List[str]]):
        self.problem = problem
        self.instance = instance
        self.round_dates = round_dates
        self.all_dates: List[str] = list(problem["dates"])
        self.slots: List[str] = [s["slot_id"] for s in problem["slots"]]
        self.venues: List[str] = [v["venue_id"] for v in problem["venues"]]
        self.team_av = problem["team_availability"]
        self.venue_av = problem["venue_availability"]
        self.prefs: Dict[str, Tuple[Optional[str], Optional[str]]] = {
            t: (p.get("preferred_slot"), p.get("preferred_venue"))
            for t, p in problem["preferences"].items()
        }

    def dates_for_round(self, round_id: Any) -> List[str]:
        return self.round_dates.get(round_id) or self.all_dates

    def teams_free(self, gene: Dict[str, Any], date: str, slot: str) -> bool:
        return (self.team_av.get((gene["team_a"], date, slot), False)
                and self.team_av.get((gene["team_b"], date, slot), False))

    def venue_free(self, venue: str, date: str, slot: str) -> bool:
        return self.venue_av.get((venue, date, slot), False)

    def resources_ok(self, gene: Dict[str, Any], date: str, slot: str, venue: str) -> bool:
        return self.teams_free(gene, date, slot) and self.venue_free(venue, date, slot)


def _copy_with(chrom: Chromosome, index: int, **changes: Any) -> Chromosome:
    """Shallow copy of the list; only the changed gene is duplicated."""
    new = chrom.copy()
    gene = dict(chrom[index])
    gene.update(changes)
    new[index] = gene
    return new


def _rounds_index(chrom: Chromosome) -> Dict[Any, List[int]]:
    idx: Dict[Any, List[int]] = {}
    for i, g in enumerate(chrom):
        idx.setdefault(g.get("round"), []).append(i)
    return idx



# Neighbourhood operators.  Each returns a NEW chromosome, or None when it
# could not build a sensible move (the original is never modified).


def reassign_resource(chrom: Chromosome, ctx: NeighborhoodContext, cfg: LSConfig,
                      rng=random) -> Optional[Chromosome]:
    """Give ONE match a new (slot, venue) - and sometimes a new date - choosing
    only combinations where both teams and the venue are available."""
    i = rng.randrange(len(chrom))
    gene = chrom[i]
    dates = ctx.dates_for_round(gene.get("round"))

    date = gene["date"]
    if len(dates) > 1 and rng.random() < cfg.p_change_date:
        date = rng.choice(dates)

    candidates = [(s, v) for s in ctx.slots for v in ctx.venues
                  if (s, v, date) != (gene["slot_id"], gene["venue_id"], gene["date"])
                  and ctx.resources_ok(gene, date, s, v)]
    if not candidates:
        return None

    if rng.random() < cfg.p_preference_bias:
        # Tier 1: exactly the (slot, venue) pair one of the teams asked for
        # (S3 is "strict": both fields must match).  Tier 2: slot OR venue.
        pairs = set()
        wanted_slots = set()
        wanted_venues = set()
        for team in (gene["team_a"], gene["team_b"]):
            ps, pv = ctx.prefs.get(team, (None, None))
            if ps and pv:
                pairs.add((ps, pv))
            if ps:
                wanted_slots.add(ps)
            if pv:
                wanted_venues.add(pv)
        exact = [c for c in candidates if c in pairs]
        partial = [(s, v) for s, v in candidates if s in wanted_slots or v in wanted_venues]
        candidates = exact or partial or candidates

    slot, venue = rng.choice(candidates)
    return _copy_with(chrom, i, date=date, slot_id=slot, venue_id=venue)


def swap_within_round(chrom: Chromosome, ctx: NeighborhoodContext, cfg: LSConfig,
                      rng=random, rounds: Optional[Dict[Any, List[int]]] = None
                      ) -> Optional[Chromosome]:
    """Swap the resources of two matches of the SAME round (round label stays)."""
    rounds = rounds if rounds is not None else _rounds_index(chrom)
    eligible = [r for r, idxs in rounds.items() if len(idxs) >= 2]
    if not eligible:
        return None
    i, j = rng.sample(rounds[rng.choice(eligible)], 2)
    a, b = chrom[i], chrom[j]

    swap_date = a["date"] != b["date"] and rng.random() < 0.5
    new_a = (b["date"] if swap_date else a["date"], b["slot_id"], b["venue_id"])
    new_b = (a["date"] if swap_date else b["date"], a["slot_id"], a["venue_id"])
    if new_a == (a["date"], a["slot_id"], a["venue_id"]):
        return None
    if not ctx.resources_ok(a, *new_a) or not ctx.resources_ok(b, *new_b):
        return None

    new = chrom.copy()
    new[i] = dict(a, date=new_a[0], slot_id=new_a[1], venue_id=new_a[2])
    new[j] = dict(b, date=new_b[0], slot_id=new_b[1], venue_id=new_b[2])
    return new


def swap_rounds(chrom: Chromosome, ctx: NeighborhoodContext, cfg: LSConfig,
                rng=random, rounds: Optional[Dict[Any, List[int]]] = None
                ) -> Optional[Chromosome]:
    """Swap the dates of two whole rounds (slot/venue stay with their match).

    Only used for rounds whose matches all share one date, and only if the new
    dates are allowed for the round (respects ``round_dates_fixed``)."""
    rounds = rounds if rounds is not None else _rounds_index(chrom)
    keys = [r for r in rounds if r is not None]
    if len(keys) < 2:
        return None
    for _ in range(8):                      # a few tries to find a legal pair
        r1, r2 = rng.sample(keys, 2)
        d1 = {chrom[i]["date"] for i in rounds[r1]}
        d2 = {chrom[i]["date"] for i in rounds[r2]}
        if len(d1) != 1 or len(d2) != 1 or d1 == d2:
            continue
        date1, date2 = next(iter(d1)), next(iter(d2))
        if date2 not in ctx.dates_for_round(r1) or date1 not in ctx.dates_for_round(r2):
            continue
        if not all(ctx.resources_ok(chrom[i], date2, chrom[i]["slot_id"], chrom[i]["venue_id"])
                   for i in rounds[r1]):
            continue
        if not all(ctx.resources_ok(chrom[i], date1, chrom[i]["slot_id"], chrom[i]["venue_id"])
                   for i in rounds[r2]):
            continue
        new = chrom.copy()
        for i in rounds[r1]:
            new[i] = dict(chrom[i], date=date2)
        for i in rounds[r2]:
            new[i] = dict(chrom[i], date=date1)
        return new
    return None


def generate_neighbor(chrom: Chromosome, ctx: NeighborhoodContext, cfg: LSConfig,
                      rng=random, rounds: Optional[Dict[Any, List[int]]] = None
                      ) -> Optional[Chromosome]:
    """Pick one operator at random (weights in ``LSConfig``) and apply it."""
    x = rng.random() * (cfg.p_reassign + cfg.p_swap_within_round + cfg.p_swap_rounds)
    if x < cfg.p_reassign:
        return reassign_resource(chrom, ctx, cfg, rng)
    if x < cfg.p_reassign + cfg.p_swap_within_round:
        return swap_within_round(chrom, ctx, cfg, rng, rounds)
    return swap_rounds(chrom, ctx, cfg, rng, rounds)



# Local search proper


def local_search(individual: Individual, ctx: NeighborhoodContext,
                 cfg: LSConfig = LSConfig(), max_evals: Optional[int] = None,
                 rng=random) -> Tuple[Individual, LSStats]:
    """Improve ``individual``; returns (improved_individual, stats).

    The input is never modified.  Every accepted move is re-scored with the
    shared official fitness (no stale cache).  The comparison is
    ``Individual.__lt__`` -> hard violations dominate, exactly like the GA.
    """
    budget = cfg.max_evals if max_evals is None else max_evals
    stats = LSStats(calls=1, start_fitness=individual.fitness_value)
    current = individual
    instance = ctx.instance
    rounds = _rounds_index(current.chromosome)       # round membership never changes
    attempts = 0
    max_attempts = budget * 4 + 20                   # guard against operators returning None

    if cfg.strategy == "first":
        failures = 0
        while stats.evaluations < budget and attempts < max_attempts:
            attempts += 1
            nb = generate_neighbor(current.chromosome, ctx, cfg, rng, rounds)
            if nb is None:
                continue
            cand = evaluate(nb, instance)
            stats.evaluations += 1
            if cand < current:
                current = cand
                stats.improvements += 1
                failures = 0
            else:
                failures += 1
                if failures >= cfg.patience:
                    stats.converged = True
                    break
    else:  # best improvement
        while stats.evaluations < budget and attempts < max_attempts:
            best: Optional[Individual] = None
            sampled = 0
            while (sampled < cfg.best_sample_size and stats.evaluations < budget
                   and attempts < max_attempts):
                attempts += 1
                nb = generate_neighbor(current.chromosome, ctx, cfg, rng, rounds)
                if nb is None:
                    continue
                cand = evaluate(nb, instance)
                stats.evaluations += 1
                sampled += 1
                if best is None or cand < best:
                    best = cand
            if best is not None and best < current:
                current = best
                stats.improvements += 1
            elif sampled >= cfg.best_sample_size:
                stats.converged = True
                break

    stats.end_fitness = current.fitness_value
    return current, stats
