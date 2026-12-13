"""
Run the Memetic Algorithm on the 8 / 12 / 18-team benchmarks (same seeds,
population sizes and generations as run_ga_experiments.py) and compare with
the GA results if ``outputs/ga_experiment_results.csv`` exists.

Usage:
    python run_ma_experiments.py                       # all instances, first improvement
    python run_ma_experiments.py --strategy best       # best improvement
    python run_ma_experiments.py --instances 8_teams   # only one instance
    python run_ma_experiments.py --compare-strategies  # first vs best, files tagged _first/_best
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from memetic_algorithm import run_all_ma_experiments


def _read(path):
    p = Path(path)
    if not p.is_file():
        return []
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _by_instance(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["instance_id"].rsplit("_seed", 1)[0]].append(r)
    return groups


def print_comparison(output_dir, ma_files):
    ga = _by_instance(_read(Path(output_dir) / "ga_experiment_results.csv"))
    print("\n" + "=" * 78)
    print("GA vs MA  (mean over seeds; lower fitness is better)")
    print("=" * 78)
    print(f"{'instance':<10} {'algorithm':<26} {'feas':>5} {'fitness':>9} {'S1':>7} {'S2':>7} {'S3':>7} {'time(s)':>8}")
    names = sorted({k for f in ma_files for k in _by_instance(_read(f))}, key=lambda s: int(s.split('_')[0]))
    for inst in names:
        blocks = []
        if inst in ga:
            blocks.append(("GeneticAlgorithm", ga[inst]))
        for f in ma_files:
            rows = _by_instance(_read(f)).get(inst)
            if rows:
                label = "MemeticAlgorithm" + (f" ({Path(f).stem.split('results')[-1].strip('_')})" if len(ma_files) > 1 else "")
                blocks.append((label, rows))
        for label, rows in blocks:
            feas = sum(r["feasible"] == "True" for r in rows)
            m = lambda k: mean(float(r[k]) for r in rows)
            print(f"{inst:<10} {label:<26} {feas}/{len(rows)}  {m('fitness'):>9.4f} {m('S1'):>7.3f} "
                  f"{m('S2'):>7.3f} {m('S3'):>7.3f} {m('runtime_seconds'):>8.1f}")
        print("-" * 78)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="outputs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    ap.add_argument("--instances", nargs="+", default=None, help="e.g. 8_teams 12_teams 18_teams")
    ap.add_argument("--strategy", choices=["first", "best"], default="first")
    ap.add_argument("--compare-strategies", action="store_true")
    ap.add_argument("--ls-max-evals", type=int, default=150)
    ap.add_argument("--ls-patience", type=int, default=60)
    ap.add_argument("--ls-evals-per-generation", type=int, default=600)
    ap.add_argument("--population-size", type=int, default=None)
    ap.add_argument("--max-generations", type=int, default=None)
    ap.add_argument("--save-per-run", action="store_true",
                    help="also save history/plot/schedule files for EVERY run (many files)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    base = {"ls_max_evals": args.ls_max_evals,
            "ls_patience": args.ls_patience,
            "ls_evals_per_generation": args.ls_evals_per_generation,
            "verbose": not args.quiet}
    if args.population_size:
        base["population_size"] = args.population_size
    if args.max_generations:
        base["max_generations"] = args.max_generations

    files = []
    runs = [("first", "_first"), ("best", "_best")] if args.compare_strategies else [(args.strategy, "")]
    for strategy, tag in runs:
        run_all_ma_experiments(args.output_dir, args.seeds, dict(base, ls_strategy=strategy),
                               instances=args.instances, tag=tag,
                               save_per_run=args.save_per_run)
        files.append(Path(args.output_dir) / f"ma_experiment_results{tag}.csv")

    print_comparison(args.output_dir, files)


if __name__ == "__main__":
    main()
