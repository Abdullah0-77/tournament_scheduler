"""
Run GA experiments on all benchmark instances (8, 12, 18 teams).

Usage:
    python run_ga_experiments.py
"""

from genetic_algorithm import run_all_experiments


def main():
    results = run_all_experiments(
        output_dir="outputs",
        seeds=[42, 123, 456],
        config_overrides={
            "verbose": True,
        },
    )

    print("\n" + "=" * 70)
    print("EXPERIMENT SUMMARY")
    print("=" * 70)

    for r in results:
        feas = "FEASIBLE" if r.get("feasible") else "INFEASIBLE"
        fit = r.get("best_fitness")
        fit_str = f"{fit:.6f}" if fit is not None and fit != float("inf") else "N/A"
        print(f"  {r['instance_id']:>25s} | {feas:>10s} | fitness={fit_str:>12s} | "
              f"HV={r.get('hard_violations', '?'):>4} | "
              f"time={r.get('execution_time', 0):.1f}s")

    print("\nDone.")


if __name__ == "__main__":
    main()
