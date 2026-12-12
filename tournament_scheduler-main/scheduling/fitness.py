
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .constraints import validate, validate_normalized
from .instance import Instance
from .objectives import evaluate_soft_grouped
from .schedule import InvalidCandidateError, group_schedule, normalize_schedule

LAMBDA = 100.0
DEFAULT_WEIGHTS = {"S1": 0.40, "S2": 0.30, "S3": 0.30}
WEIGHT_TOLERANCE = 1e-9


def normalize_weights(weights: Mapping[str, float] | Sequence[float] | None = None,
                      auto_normalize: bool = False) -> dict[str, float]:
    if weights is None:
        result = dict(DEFAULT_WEIGHTS)
    elif isinstance(weights, Mapping):
        if set(weights) != {"S1", "S2", "S3"}:
            raise ValueError("weights must contain exactly S1, S2, and S3")
        result = {key: float(weights[key]) for key in ("S1", "S2", "S3")}
    elif isinstance(weights, Sequence) and not isinstance(weights, (str, bytes)) and len(weights) == 3:
        result = dict(zip(("S1", "S2", "S3"), map(float, weights)))
    else:
        raise ValueError("weights must be a mapping or a three-value sequence")
    if any(not math.isfinite(value) or value < 0 for value in result.values()):
        raise ValueError("weights must be finite and non-negative")
    maximum = max(result.values())
    if maximum == 0:
        raise ValueError("all-zero soft weights are not allowed")
    if auto_normalize:
        scaled = {key: value / maximum for key, value in result.items()}
        scaled_total = math.fsum(scaled.values())
        return {key: value / scaled_total for key, value in scaled.items()}
    try:
        total = math.fsum(result.values())
    except OverflowError as exc:
        raise ValueError("weight sum must be finite") from exc
    if not math.isfinite(total):
        raise ValueError("weight sum must be finite")
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=WEIGHT_TOLERANCE):
        raise ValueError("weights must sum to 1 within 1e-9")
    return result


def fitness(schedule: Iterable[Mapping[str, Any]], instance: Instance,
            weights: Mapping[str, float] | Sequence[float] | None = None,
            preference_mode: str | None = None, s1_mode: str | None = None,
            s1_target_factor: float | None = None,
            auto_normalize_weights: bool = False) -> dict[str, Any]:
    selected_weights = normalize_weights(weights, auto_normalize=auto_normalize_weights)
    try:
        candidate = list(schedule)
    except TypeError:
        candidate = schedule
    try:
        normalized = normalize_schedule(candidate, instance)
    except (InvalidCandidateError, TypeError, ValueError):
        hard = validate(candidate, instance)
    else:
        grouped = group_schedule(normalized)
        hard = validate_normalized(normalized, instance, grouped)
    if hard["status"] == "invalid_candidate":
        return {"fitness": None, "hard_violations": None, "soft_penalty": None,
                "S": None, "S1": None, "S2": None, "S3": None,
                "feasible": False, "status": "invalid_candidate", "errors": hard["errors"]}
    components = evaluate_soft_grouped(grouped[0], instance, preference_mode, s1_mode, s1_target_factor)
    soft = math.fsum(selected_weights[key] * components[key] for key in ("S1", "S2", "S3"))
    soft = min(1.0, max(0.0, soft))
    hard_total = int(hard["H_total"])
    value = LAMBDA * hard_total + soft
    return {"fitness": value, "hard_violations": hard_total, "soft_penalty": soft, "S": soft,
            **components, "feasible": hard_total == 0, "status": "valid", "errors": hard["errors"]}
