"""Tests for local_search.py and memetic_algorithm.py (official scheduling API).

Run:  python -m pytest test_memetic.py -q      (or: python test_memetic.py)
"""
import copy
import random

from data_loader import load_dataset
from problem_model import build_problem
from greedy_baseline import generate_greedy_schedule
from scheduling import load_instance, validate
from genetic_algorithm import evaluate, _get_round_dates, mutate
from local_search import (LSConfig, NeighborhoodContext, local_search, reassign_resource,
                          swap_within_round, swap_rounds, generate_neighbor)
from memetic_algorithm import MAConfig, run_ma, local_search_phase

_STATE = {}


def _env():
    if not _STATE:
        data = load_dataset("dataset")
        inst = load_instance("dataset")
        prob = build_problem(data)
        rd = _get_round_dates(prob, inst)
        base = generate_greedy_schedule(prob)
        _STATE.update(inst=inst, prob=prob, rd=rd, base=base,
                      ctx=NeighborhoodContext(prob, inst, rd),
                      ind=evaluate(base, inst))
    return _STATE


def _same_identity(a, b):
    ka = {g["match_id"]: (g["team_a"], g["team_b"], g["round"]) for g in a}
    kb = {g["match_id"]: (g["team_a"], g["team_b"], g["round"]) for g in b}
    return ka == kb and len(a) == len(b)


def test_greedy_baseline_is_feasible_and_scored_with_official_fitness():
    e = _env()
    assert validate(e["base"], e["inst"])["feasible"]
    assert e["ind"].feasible and e["ind"].fitness_value <= 1.0


def test_operators_do_not_modify_the_input_schedule():
    e = _env()
    snapshot = copy.deepcopy(e["base"])
    random.seed(0)
    cfg = LSConfig()
    for op in (reassign_resource, swap_within_round, swap_rounds):
        for _ in range(30):
            op(e["base"], e["ctx"], cfg)
    assert e["base"] == snapshot


def test_operators_keep_matches_teams_and_round_labels():
    e = _env()
    random.seed(1)
    cfg = LSConfig()
    produced = 0
    for _ in range(300):
        nb = generate_neighbor(e["base"], e["ctx"], cfg)
        if nb is None:
            continue
        produced += 1
        assert _same_identity(e["base"], nb)           # FIXED_ROUNDS preserved
        assert len({g["match_id"] for g in nb}) == len(e["base"])
    assert produced > 100


def test_neighbors_are_structurally_valid_candidates():
    e = _env()
    random.seed(2)
    cfg = LSConfig()
    for _ in range(100):
        nb = generate_neighbor(e["base"], e["ctx"], cfg)
        if nb is not None:
            assert validate(nb, e["inst"])["status"] == "valid"


def test_swap_within_round_only_swaps_inside_one_round():
    e = _env()
    random.seed(3)
    for _ in range(100):
        nb = swap_within_round(e["base"], e["ctx"], LSConfig())
        if nb is None:
            continue
        changed = [i for i, (a, b) in enumerate(zip(e["base"], nb)) if a is not b]
        assert len(changed) == 2
        assert e["base"][changed[0]]["round"] == e["base"][changed[1]]["round"]


def test_local_search_never_worsens_and_stays_feasible():
    e = _env()
    for strategy in ("first", "best"):
        random.seed(4)
        out, st = local_search(e["ind"], e["ctx"], LSConfig(strategy=strategy, max_evals=300))
        assert not (e["ind"] < out)                    # never worse than the start
        assert out.feasible
        assert st.evaluations <= 300
        assert _same_identity(e["base"], out.chromosome)
        assert validate(out.chromosome, e["inst"])["H_total"] == 0


def test_local_search_improves_greedy_baseline():
    e = _env()
    random.seed(5)
    out, st = local_search(e["ind"], e["ctx"], LSConfig(strategy="first", max_evals=800))
    assert out.fitness_value < e["ind"].fitness_value
    assert st.improvements > 0


def test_local_search_does_not_mutate_its_input():
    e = _env()
    snapshot = copy.deepcopy(e["ind"].chromosome)
    random.seed(6)
    local_search(e["ind"], e["ctx"], LSConfig(max_evals=100))
    assert e["ind"].chromosome == snapshot


def test_local_search_can_reduce_hard_violations_of_infeasible_start():
    e = _env()
    random.seed(7)
    broken = mutate(e["base"], e["prob"], e["rd"], prob=0.4)
    start = evaluate(broken, e["inst"])
    assert not start.feasible
    out, _ = local_search(start, e["ctx"], LSConfig(max_evals=600))
    assert out.fitness_value <= start.fitness_value     # F = 100*H + S never goes up
    assert out.fitness_result["hard_violations"] <= start.fitness_result["hard_violations"]


def test_ls_phase_respects_generation_budget_and_updates_population():
    e = _env()
    random.seed(8)
    pop = [evaluate(copy.deepcopy(e["base"]), e["inst"]) for _ in range(5)]
    cfg = MAConfig(ls_evals_per_generation=120, ls_max_evals=100, num_elites=1)
    before = [p.fitness_value for p in pop]
    pop, st = local_search_phase(pop, e["ctx"], cfg, {})
    assert st.evaluations <= 120
    assert all(p.fitness_value <= b for p, b in zip(pop, before))


def test_run_ma_smoke_returns_feasible_not_worse_than_greedy():
    e = _env()
    cfg = MAConfig(population_size=16, max_generations=3, random_seed=11,
                   ls_evals_per_generation=150, verbose=False)
    res = run_ma(e["prob"], e["inst"], cfg, "dataset")
    assert res.best_individual.feasible
    assert res.best_individual.fitness_value <= e["ind"].fitness_value + 1e-12
    assert res.ls_evaluations > 0 and res.total_evaluations >= res.ls_evaluations
    assert validate(res.best_schedule, e["inst"])["H_total"] == 0


def test_run_ma_is_reproducible_for_the_same_seed():
    e = _env()
    cfg = MAConfig(population_size=12, max_generations=2, random_seed=5,
                   ls_evals_per_generation=80, verbose=False)
    a = run_ma(e["prob"], e["inst"], cfg, "dataset").best_individual.fitness_value
    b = run_ma(e["prob"], e["inst"], cfg, "dataset").best_individual.fitness_value
    assert a == b


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"[PASS] {t.__name__}")
    print(f"\n{len(tests)} tests passed.")
