from pathlib import Path
from typing import Any, Mapping
import pandas as pd

from data_loader import DEFAULT_DATASET_DIR, load_dataset
from problem_model import build_problem
from greedy_baseline import generate_greedy_schedule
from scheduling import fitness, load_instance, validate


def save_schedule(schedule: list[dict[str, Any]], output_file: str | Path) -> None:
    path = Path(output_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(schedule).to_csv(path, index=False)
    print(f"Schedule saved to: {path.resolve()}")


def print_shared_validation_report(report: Mapping[str, Any]) -> None:
    if report["status"] == "invalid_candidate":
        print("Invalid candidate:", "; ".join(report["errors"]))
        return
    if report["feasible"]:
        print("Schedule is FEASIBLE. H1-H6 are all zero.")
        return
    counts = ", ".join(f"H{i}={report[f'H{i}']}" for i in range(1, 7))
    print(f"Schedule is NOT feasible. H_total={report['H_total']} ({counts})")
    if report["H6_shortfall_hours"]:
        print(f"Minimum-rest shortfall: {report['H6_shortfall_hours']:.2f} hours")


def main() -> None:
    print("\nSPORTS TOURNAMENT SCHEDULING")
    print("================================")

    print("\n1. Loading dataset...")
    data = load_dataset(DEFAULT_DATASET_DIR)
    scoring_instance = load_instance(DEFAULT_DATASET_DIR)
    print("Dataset validation successful.")

    print("\n2. Building problem...")
    problem = build_problem(data)
    print(f"Teams: {len(problem['teams'])} | Matches: {len(problem['matches'])} | "
          f"Venues: {len(problem['venues'])} | Slots: {len(problem['slots'])} | "
          f"Dates: {len(problem['dates'])}")

    print("\n3. Checking the reference schedule...")
    if data["feasible_schedule"] is not None:
        reference = data["feasible_schedule"].to_dict("records")
        print_shared_validation_report(validate(reference, scoring_instance))

    print("\n4. Generating greedy baseline...")
    schedule = generate_greedy_schedule(problem)

    if schedule is None:
        print("Greedy baseline could not find a schedule.")
        return

    print("\n5. Checking the greedy schedule...")
    hard_report = validate(schedule, scoring_instance)
    print_shared_validation_report(hard_report)
    if hard_report["status"] == "valid":
        score = fitness(schedule, scoring_instance)
        print(f"Fitness: {score['fitness']:.6f} | Soft penalty: {score['soft_penalty']:.6f} | "
              f"S1: {score['S1']:.4f} | S2: {score['S2']:.4f} | S3: {score['S3']:.4f}")

    print("\n6. Saving...")
    save_schedule(schedule, "outputs/greedy_baseline.csv")


if __name__ == "__main__":
    main()
