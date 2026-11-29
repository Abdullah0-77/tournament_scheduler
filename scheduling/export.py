
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

RESULT_COLUMNS = (
    "instance_id", "algorithm", "seed", "parameters", "feasible", "H_total",
    "H1", "H2", "H3", "H4", "H5", "H6", "H6_shortfall_hours", "S",
    "S1", "S2", "S3", "fitness", "runtime_seconds",
)


def experiment_row(instance_id: str, algorithm: str, seed: int | str,
                   parameters: Mapping[str, Any], hard: Mapping[str, Any],
                   scored: Mapping[str, Any], runtime_seconds: float) -> dict[str, Any]:
    runtime = float(runtime_seconds)
    if not math.isfinite(runtime) or runtime < 0:
        raise ValueError("runtime_seconds must be finite and non-negative")
    if hard.get("status") != "valid" or scored.get("status") != "valid":
        raise ValueError("invalid candidates cannot be written as experiment runs")
    return {
        "instance_id": instance_id,
        "algorithm": algorithm,
        "seed": seed,
        "parameters": json.dumps(parameters, sort_keys=True, separators=(",", ":")),
        "feasible": bool(hard["feasible"]),
        **{key: hard[key] for key in ("H_total", "H1", "H2", "H3", "H4", "H5", "H6", "H6_shortfall_hours")},
        "S": scored["soft_penalty"],
        "S1": scored["S1"], "S2": scored["S2"], "S3": scored["S3"],
        "fitness": scored["fitness"], "runtime_seconds": runtime,
    }


def export_experiment_results(rows: Iterable[Mapping[str, Any]],
                              output: str | Path = "experiment_results.csv") -> Path:
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=RESULT_COLUMNS, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            missing = set(RESULT_COLUMNS) - set(row)
            if missing:
                raise ValueError(f"experiment result missing fields: {sorted(missing)}")
            writer.writerow(dict(row))
    return destination
