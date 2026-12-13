"""Reusable, Streamlit-independent Backend integration API for TournaPro.

This module exposes dataset management, problem construction, algorithm
execution (Greedy baseline, Genetic Algorithm, Memetic Algorithm), schedule
evaluation, and result retrieval by delegating directly to the existing
TournaPro backend modules without duplicating or modifying any scheduling
algorithms.

Importing this module has no side effects: it does not run algorithms,
load datasets, write output files, or print to stdout.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
import difflib
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Optional

import pandas as pd

BACKEND_ROOT = Path(__file__).resolve().parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from data_loader import (  # noqa: E402
    CSV_FILES,
    DEFAULT_DATASET_DIR,
    load_dataset as _raw_load_dataset,
    resolve_dataset_folder,
    validate_dataset as _raw_validate_dataset,
)
from feasibility import validate_schedule as _legacy_validate_schedule  # noqa: E402
from genetic_algorithm import (  # noqa: E402
    GAConfig,
    GAResult,
    _INVALID_PENALTY,
    run_ga,
)
from greedy_baseline import generate_greedy_schedule  # noqa: E402
from memetic_algorithm import (  # noqa: E402
    MAConfig,
    MAResult,
    _NO_REFERENCE_FOLDER,
    run_ma,
)
from problem_model import build_problem  # noqa: E402
from scheduling import (  # noqa: E402
    Instance,
    InstanceDataError,
    fitness as official_fitness,
    load_instance,
    validate as official_validate,
)
from scheduling.objectives import evaluate_soft as official_evaluate_soft  # noqa: E402

DEFAULT_DATASET_PATH: Path = DEFAULT_DATASET_DIR

_GA_CONFIG_FIELDS = {f.name for f in fields(GAConfig)}
_MA_CONFIG_FIELDS = {f.name for f in fields(MAConfig)}


class BackendAPIError(Exception):
    """Base exception for Backend API errors."""


class InvalidConfigurationError(ValueError, BackendAPIError):
    """Raised when algorithm configuration keys or values are invalid."""


class ProblemConstructionError(RuntimeError, BackendAPIError):
    """Raised when building the scheduling problem or instance fails."""


class AlgorithmExecutionError(RuntimeError, BackendAPIError):
    """Raised when executing an optimization algorithm fails."""


class InvalidScheduleError(ValueError, BackendAPIError):
    """Raised when an executed algorithm returns a structurally invalid schedule."""


@dataclass
class SchedulingContext:
    """Validated scheduling inputs ready for algorithm execution and evaluation."""

    dataset_path: Optional[Path]
    data: dict[str, Any]
    problem: dict[str, Any]
    instance: Instance
    metadata: dict[str, Any]


@dataclass
class AlgorithmExecutionResult:
    """Unified execution result preserving raw algorithm objects and metrics."""

    algorithm_name: str
    succeeded: bool
    best_schedule: Optional[list[dict[str, Any]]]
    fitness: Optional[float]
    feasible: bool
    hard_constraints: Optional[dict[str, Any]]
    soft_penalty: Optional[float]
    soft_components: Optional[dict[str, float]]
    fitness_result: Optional[dict[str, Any]]
    execution_time: float
    optimization_history: list[dict[str, Any]]
    algorithm_config: dict[str, Any]
    metrics: dict[str, Any]
    raw_result: Any = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly summary dictionary (omitting raw_result)."""
        return {
            "algorithm_name": self.algorithm_name,
            "succeeded": self.succeeded,
            "best_schedule": copy.deepcopy(self.best_schedule),
            "fitness": (
                None
                if self.fitness is None or not math.isfinite(self.fitness)
                else float(self.fitness)
            ),
            "feasible": self.feasible,
            "hard_constraints": copy.deepcopy(self.hard_constraints),
            "soft_penalty": self.soft_penalty,
            "soft_components": copy.deepcopy(self.soft_components),
            "fitness_result": copy.deepcopy(self.fitness_result),
            "execution_time": float(self.execution_time),
            "optimization_history": copy.deepcopy(self.optimization_history),
            "algorithm_config": copy.deepcopy(self.algorithm_config),
            "metrics": copy.deepcopy(self.metrics),
        }


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _write_dataset_dict_to_dir(data: Mapping[str, Any], target_dir: Path) -> None:
    """Serialize an already-validated dataset dictionary for load_instance()."""
    for name in CSV_FILES:
        data[name].to_csv(target_dir / f"{name}.csv", index=False)

    config_payload = copy.deepcopy(dict(data["config"]))
    (target_dir / "config.json").write_text(
        json.dumps(config_payload, indent=2), encoding="utf-8"
    )

    ref = data.get("feasible_schedule")
    if ref is not None:
        if isinstance(ref, pd.DataFrame):
            ref.to_csv(target_dir / "feasible_schedule.csv", index=False)
        elif isinstance(ref, Sequence) and not isinstance(ref, (str, bytes)):
            pd.DataFrame(list(ref)).to_csv(
                target_dir / "feasible_schedule.csv", index=False
            )
        else:
            raise TypeError(
                "Dataset 'feasible_schedule' must be None, a DataFrame, or a sequence of rows."
            )


def _load_instance_from_dict(data: Mapping[str, Any]) -> Instance:
    """Apply the official scheduling.load_instance() validation to a dataset dict."""
    _raw_validate_dataset(data)
    with tempfile.TemporaryDirectory(prefix="tournapro_val_") as tmp_dir:
        root = Path(tmp_dir)
        _write_dataset_dict_to_dir(data, root)
        return load_instance(root)


def _extract_metadata(
    data: Mapping[str, Any],
    instance: Instance,
    source_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Build clean dataset metadata from validated data and Instance."""
    dates = [d.isoformat() for d in instance.dates]
    return {
        "source_path": str(source_path) if source_path is not None else None,
        "num_teams": len(instance.teams),
        "num_matches": len(instance.matches),
        "num_venues": len(instance.venues),
        "num_slots": len(instance.slots),
        "num_dates": len(dates),
        "num_preferences": len(instance.preferences),
        "dates": dates,
        "date_range": {"start": dates[0], "end": dates[-1]} if dates else None,
        "has_reference_schedule": data.get("feasible_schedule") is not None,
        "fixed_rounds": instance.fixed_rounds,
        "round_dates_fixed": instance.round_dates_fixed,
        "preference_evaluation": instance.preference_evaluation,
        "preference_mode": instance.preference_mode,
        "s1_mode": instance.s1_mode,
        "s1_target_factor": instance.s1_target_factor,
        "team_ids": list(instance.teams.keys()),
        "venue_ids": list(instance.venues.keys()),
        "slot_ids": list(instance.slots.keys()),
        "config": copy.deepcopy(instance.config),
    }


def _resolve_inputs(
    dataset_or_context: str | Path | Mapping[str, Any] | SchedulingContext | None,
) -> SchedulingContext:
    if isinstance(dataset_or_context, SchedulingContext):
        return dataset_or_context
    return prepare_scheduling_context(dataset_or_context)


def _validate_unknown_keys(
    keys: Iterable[str],
    valid_keys: set[str],
    config_name: str,
) -> None:
    unknown = sorted(set(keys) - valid_keys)
    if not unknown:
        return
    hints = []
    for key in unknown:
        close = difflib.get_close_matches(key, sorted(valid_keys), n=2, cutoff=0.5)
        if close:
            hints.append(f"'{key}' (did you mean {', '.join(repr(c) for c in close)}?)")
        else:
            hints.append(repr(key))
    raise InvalidConfigurationError(
        f"Unknown {config_name} parameter(s): {', '.join(hints)}. "
        f"Valid parameters are: {sorted(valid_keys)}"
    )


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_ga_values(cfg: GAConfig) -> None:
    if not _is_int(cfg.population_size) or cfg.population_size < 1:
        raise InvalidConfigurationError("population_size must be an integer >= 1.")
    if not _is_int(cfg.num_elites) or cfg.num_elites < 0 or cfg.num_elites >= cfg.population_size:
        raise InvalidConfigurationError(
            "num_elites must be an integer with 0 <= num_elites < population_size."
        )
    if not _is_int(cfg.max_generations) or cfg.max_generations < 0:
        raise InvalidConfigurationError("max_generations must be an integer >= 0.")
    if not _is_int(cfg.tournament_size) or cfg.tournament_size < 1:
        raise InvalidConfigurationError("tournament_size must be an integer >= 1.")
    if not _is_real_number(cfg.crossover_prob) or not (0.0 <= float(cfg.crossover_prob) <= 1.0):
        raise InvalidConfigurationError("crossover_prob must be a finite number in [0.0, 1.0].")
    if not _is_real_number(cfg.mutation_prob) or not (0.0 <= float(cfg.mutation_prob) <= 1.0):
        raise InvalidConfigurationError("mutation_prob must be a finite number in [0.0, 1.0].")
    if not _is_int(cfg.early_stopping_patience) or cfg.early_stopping_patience < 1:
        raise InvalidConfigurationError("early_stopping_patience must be an integer >= 1.")
    if not _is_int(cfg.random_seed):
        raise InvalidConfigurationError("random_seed must be an integer.")
    if not isinstance(cfg.verbose, bool):
        raise InvalidConfigurationError("verbose must be a bool.")
    if (cfg.max_matches_per_team_per_day is not None
            and (not _is_int(cfg.max_matches_per_team_per_day)
                 or cfg.max_matches_per_team_per_day < 1)):
        raise InvalidConfigurationError(
            "max_matches_per_team_per_day must be None or an integer >= 1."
        )


def _validate_ma_values(cfg: MAConfig) -> None:
    _validate_ga_values(cfg)
    if cfg.ls_strategy not in ("first", "best"):
        raise InvalidConfigurationError("ls_strategy must be 'first' or 'best'.")
    if not _is_int(cfg.ls_max_evals) or cfg.ls_max_evals < 0:
        raise InvalidConfigurationError("ls_max_evals must be an integer >= 0.")
    if not _is_int(cfg.ls_patience) or cfg.ls_patience < 1:
        raise InvalidConfigurationError("ls_patience must be an integer >= 1.")
    if not _is_int(cfg.ls_best_sample_size) or cfg.ls_best_sample_size < 1:
        raise InvalidConfigurationError("ls_best_sample_size must be an integer >= 1.")
    if not _is_int(cfg.ls_evals_per_generation) or cfg.ls_evals_per_generation < 0:
        raise InvalidConfigurationError("ls_evals_per_generation must be an integer >= 0.")
    if not _is_int(cfg.ls_top_infeasible) or cfg.ls_top_infeasible < 0:
        raise InvalidConfigurationError("ls_top_infeasible must be an integer >= 0.")
    if not isinstance(cfg.ls_on_initial_population, bool):
        raise InvalidConfigurationError("ls_on_initial_population must be a bool.")
    if not isinstance(cfg.use_reference_seed, bool):
        raise InvalidConfigurationError("use_reference_seed must be a bool.")
    if cfg.max_time_seconds is not None and (
        not _is_real_number(cfg.max_time_seconds) or float(cfg.max_time_seconds) <= 0.0
    ):
        raise InvalidConfigurationError("max_time_seconds must be None or a positive finite number.")


def _serialize_history(history: Sequence[Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for rec in history:
        row = asdict(rec)
        for key in ("best_fitness", "avg_fitness", "worst_fitness"):
            val = row.get(key)
            if val == _INVALID_PENALTY or (isinstance(val, float) and not math.isfinite(val)):
                row[key] = None
        records.append(row)
    return records


# ---------------------------------------------------------------------------
# 1. Dataset Management
# ---------------------------------------------------------------------------


def load_default_dataset() -> dict[str, Any]:
    """Load and validate the bundled default 18-team dataset."""
    return load_external_dataset(DEFAULT_DATASET_PATH)


def load_external_dataset(dataset_path: str | Path) -> dict[str, Any]:
    """Load and validate a dataset from a directory path (relative or absolute)."""
    if dataset_path is None:
        raise ValueError("dataset_path must not be None; use load_default_dataset() instead.")
    resolved = resolve_dataset_folder(dataset_path)
    data = _raw_load_dataset(resolved)
    # Enforce full official instance structural rules as well so invalid datasets
    # cannot pass data_loader alone.
    load_instance(resolved)
    return data


def validate_dataset(
    dataset_or_path: str | Path | Mapping[str, Any],
    *,
    raise_on_error: bool = False,
) -> dict[str, Any]:
    """Validate a dataset folder or an already-loaded dataset dictionary.

    Both paths apply the exact same validation pipeline:
    ``data_loader.validate_dataset`` AND ``scheduling.load_instance``.
    """
    if dataset_or_path is None:
        raise ValueError("dataset_or_path must not be None.")

    is_mapping = isinstance(dataset_or_path, Mapping)
    source_type = "dict" if is_mapping else "folder"

    try:
        if is_mapping:
            data = dict(dataset_or_path)
            instance = _load_instance_from_dict(data)
            metadata = _extract_metadata(data, instance, source_path=None)
        else:
            if not isinstance(dataset_or_path, (str, Path)):
                raise TypeError(
                    "dataset_or_path must be a folder path (str/Path) or a dataset dictionary."
                )
            resolved = resolve_dataset_folder(dataset_or_path)
            data = _raw_load_dataset(resolved)
            instance = load_instance(resolved)
            metadata = _extract_metadata(data, instance, source_path=resolved)
        return {
            "valid": True,
            "source_type": source_type,
            "errors": [],
            "error_type": None,
            "metadata": metadata,
        }
    except (
        FileNotFoundError,
        NotADirectoryError,
        InstanceDataError,
        ValueError,
        TypeError,
    ) as exc:
        if raise_on_error:
            raise
        return {
            "valid": False,
            "source_type": source_type,
            "errors": [str(exc)],
            "error_type": type(exc).__name__,
            "metadata": None,
        }


def inspect_dataset(dataset_or_path: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    """Validate and return rich metadata for a dataset folder or dictionary."""
    result = validate_dataset(dataset_or_path, raise_on_error=True)
    return result["metadata"]


# ---------------------------------------------------------------------------
# 2. Problem Construction
# ---------------------------------------------------------------------------


def load_scheduling_instance(
    dataset_or_path: str | Path | Mapping[str, Any] = DEFAULT_DATASET_PATH,
) -> Instance:
    """Load the official immutable ``Instance`` from a folder or dataset dict."""
    if isinstance(dataset_or_path, Mapping):
        return _load_instance_from_dict(dataset_or_path)
    resolved = resolve_dataset_folder(dataset_or_path)
    _raw_load_dataset(resolved)
    return load_instance(resolved)


def build_scheduling_problem(
    dataset_or_path: str | Path | Mapping[str, Any] = DEFAULT_DATASET_PATH,
) -> dict[str, Any]:
    """Build the problem dictionary using ``problem_model.build_problem``."""
    context = prepare_scheduling_context(dataset_or_path)
    return context.problem


def prepare_scheduling_context(
    dataset_or_path: str | Path | Mapping[str, Any] | None = None,
) -> SchedulingContext:
    """Load, validate, and construct both ``problem`` and ``instance``."""
    if dataset_or_path is None:
        source: str | Path | Mapping[str, Any] = DEFAULT_DATASET_PATH
    else:
        source = dataset_or_path

    if isinstance(source, Mapping):
        data = dict(source)
        instance = _load_instance_from_dict(data)
        dataset_path: Optional[Path] = None
    elif isinstance(source, (str, Path)):
        dataset_path = resolve_dataset_folder(source)
        data = _raw_load_dataset(dataset_path)
        instance = load_instance(dataset_path)
    else:
        raise TypeError(
            "dataset_or_path must be None, a path (str/Path), or a dataset dictionary."
        )

    try:
        problem = build_problem(data)
    except Exception as exc:
        raise ProblemConstructionError(f"Failed to build scheduling problem: {exc}") from exc

    metadata = _extract_metadata(data, instance, source_path=dataset_path)
    return SchedulingContext(
        dataset_path=dataset_path,
        data=data,
        problem=problem,
        instance=instance,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# 3. Configuration Inspection & Validation
# ---------------------------------------------------------------------------


def get_default_ga_config() -> dict[str, Any]:
    """Return a copy of the default ``GAConfig`` parameter values."""
    return asdict(GAConfig())


def get_default_ma_config() -> dict[str, Any]:
    """Return a copy of the default ``MAConfig`` parameter values."""
    return asdict(MAConfig())


def build_ga_config(
    config: GAConfig | Mapping[str, Any] | None = None,
    **overrides: Any,
) -> GAConfig:
    """Validate and construct a ``GAConfig`` preserving original defaults."""
    if isinstance(config, MAConfig):
        raise InvalidConfigurationError(
            "Received MAConfig for Genetic Algorithm; pass a GAConfig or valid GA mapping."
        )
    if config is None:
        base: dict[str, Any] = {}
    elif isinstance(config, GAConfig):
        base = asdict(config)
    elif isinstance(config, Mapping):
        _validate_unknown_keys(config.keys(), _GA_CONFIG_FIELDS, "GAConfig")
        base = dict(config)
    else:
        raise InvalidConfigurationError(
            "config must be None, a GAConfig instance, or a mapping of GA parameters."
        )

    _validate_unknown_keys(overrides.keys(), _GA_CONFIG_FIELDS, "GAConfig")
    base.update(overrides)
    cfg = GAConfig(**base)
    _validate_ga_values(cfg)
    return cfg


def build_ma_config(
    config: MAConfig | Mapping[str, Any] | None = None,
    **overrides: Any,
) -> MAConfig:
    """Validate and construct an ``MAConfig`` preserving original defaults."""
    if config is None:
        base: dict[str, Any] = {}
    elif isinstance(config, MAConfig):
        base = asdict(config)
    elif isinstance(config, GAConfig):
        raise InvalidConfigurationError(
            "Received GAConfig for Memetic Algorithm; pass an MAConfig or mapping."
        )
    elif isinstance(config, Mapping):
        _validate_unknown_keys(config.keys(), _MA_CONFIG_FIELDS, "MAConfig")
        base = dict(config)
    else:
        raise InvalidConfigurationError(
            "config must be None, an MAConfig instance, or a mapping of MA parameters."
        )

    _validate_unknown_keys(overrides.keys(), _MA_CONFIG_FIELDS, "MAConfig")
    base.update(overrides)
    cfg = MAConfig(**base)
    _validate_ma_values(cfg)
    return cfg


# ---------------------------------------------------------------------------
# 4. Schedule Evaluation
# ---------------------------------------------------------------------------


def validate_schedule_feasibility(
    schedule: Iterable[Mapping[str, Any]],
    instance: Instance,
) -> dict[str, Any]:
    """Evaluate hard constraints H1-H6 using ``scheduling.validate``."""
    return official_validate(schedule, instance)


def evaluate_legacy_feasibility(
    schedule: list[dict[str, Any]],
    problem: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate detailed violation records using ``feasibility.validate_schedule``."""
    return _legacy_validate_schedule(schedule, problem)


def evaluate_schedule_fitness(
    schedule: Iterable[Mapping[str, Any]],
    instance: Instance,
    weights: Mapping[str, float] | Sequence[float] | None = None,
    preference_mode: Optional[str] = None,
    s1_mode: Optional[str] = None,
    s1_target_factor: Optional[float] = None,
    auto_normalize_weights: bool = False,
) -> dict[str, Any]:
    """Evaluate official fitness and soft objectives using ``scheduling.fitness``."""
    return official_fitness(
        schedule,
        instance,
        weights=weights,
        preference_mode=preference_mode,
        s1_mode=s1_mode,
        s1_target_factor=s1_target_factor,
        auto_normalize_weights=auto_normalize_weights,
    )


def evaluate_soft_objectives(
    schedule: Iterable[Mapping[str, Any]],
    instance: Instance,
    preference_mode: Optional[str] = None,
    s1_mode: Optional[str] = None,
    s1_target_factor: Optional[float] = None,
) -> dict[str, float]:
    """Evaluate S1, S2, S3 soft objectives using ``scheduling.objectives.evaluate_soft``."""
    return official_evaluate_soft(
        schedule,
        instance,
        preference_mode=preference_mode,
        s1_mode=s1_mode,
        s1_target_factor=s1_target_factor,
    )


def evaluate_schedule(
    schedule: Iterable[Mapping[str, Any]],
    instance: Instance,
    *,
    weights: Mapping[str, float] | Sequence[float] | None = None,
    preference_mode: Optional[str] = None,
    s1_mode: Optional[str] = None,
    s1_target_factor: Optional[float] = None,
    auto_normalize_weights: bool = False,
) -> dict[str, Any]:
    """Run both official hard-constraint validation and fitness scoring."""
    schedule_list = list(schedule)
    hard = official_validate(schedule_list, instance)
    scored = official_fitness(
        schedule_list,
        instance,
        weights=weights,
        preference_mode=preference_mode,
        s1_mode=s1_mode,
        s1_target_factor=s1_target_factor,
        auto_normalize_weights=auto_normalize_weights,
    )
    soft_components = (
        {"S1": scored["S1"], "S2": scored["S2"], "S3": scored["S3"]}
        if scored.get("status") == "valid"
        else None
    )
    return {
        "status": scored.get("status"),
        "feasible": bool(scored.get("feasible", False)),
        "fitness": scored.get("fitness"),
        "soft_penalty": scored.get("soft_penalty"),
        "soft_components": soft_components,
        "hard_constraints": hard,
        "fitness_result": scored,
    }


# ---------------------------------------------------------------------------
# 5. Algorithm Execution & Result Retrieval
# ---------------------------------------------------------------------------


def run_greedy(
    source: str | Path | Mapping[str, Any] | SchedulingContext | None = None,
) -> AlgorithmExecutionResult:
    """Execute the original Greedy baseline and evaluate its output."""
    ctx = _resolve_inputs(source)

    start = time.perf_counter()
    try:
        schedule = generate_greedy_schedule(ctx.problem)
    except Exception as exc:
        raise AlgorithmExecutionError(f"Greedy baseline execution failed: {exc}") from exc
    elapsed = time.perf_counter() - start

    if schedule is None:
        return AlgorithmExecutionResult(
            algorithm_name="GreedyBaseline",
            succeeded=False,
            best_schedule=None,
            fitness=None,
            feasible=False,
            hard_constraints=None,
            soft_penalty=None,
            soft_components=None,
            fitness_result=None,
            execution_time=elapsed,
            optimization_history=[],
            algorithm_config={},
            metrics={},
            raw_result=None,
        )

    evaluation = evaluate_schedule(schedule, ctx.instance)
    if evaluation["status"] == "invalid_candidate":
        raise InvalidScheduleError(
            f"Greedy baseline produced an invalid candidate schedule: "
            f"{evaluation['hard_constraints'].get('errors')}"
        )

    return AlgorithmExecutionResult(
        algorithm_name="GreedyBaseline",
        succeeded=True,
        best_schedule=schedule,
        fitness=evaluation["fitness"],
        feasible=evaluation["feasible"],
        hard_constraints=evaluation["hard_constraints"],
        soft_penalty=evaluation["soft_penalty"],
        soft_components=evaluation["soft_components"],
        fitness_result=evaluation["fitness_result"],
        execution_time=elapsed,
        optimization_history=[],
        algorithm_config={},
        metrics={},
        raw_result=None,
    )


def _run_with_optional_ref_dir(ctx: SchedulingContext, callback):
    """Provide a folder path for reference schedule seeding even for dict inputs."""
    if ctx.dataset_path is not None:
        return callback(str(ctx.dataset_path))
    ref = ctx.data.get("feasible_schedule")
    if ref is None:
        return callback(_NO_REFERENCE_FOLDER)
    with tempfile.TemporaryDirectory(prefix="tournapro_ref_") as tmp_dir:
        root = Path(tmp_dir)
        if isinstance(ref, pd.DataFrame):
            ref.to_csv(root / "feasible_schedule.csv", index=False)
        else:
            pd.DataFrame(list(ref)).to_csv(root / "feasible_schedule.csv", index=False)
        return callback(str(root))


def run_genetic_algorithm(
    source: str | Path | Mapping[str, Any] | SchedulingContext | None = None,
    config: GAConfig | Mapping[str, Any] | None = None,
    **overrides: Any,
) -> AlgorithmExecutionResult:
    """Execute the original Genetic Algorithm with validated configuration."""
    ctx = _resolve_inputs(source)
    cfg = build_ga_config(config, **overrides)

    try:
        ga_result: GAResult = _run_with_optional_ref_dir(
            ctx,
            lambda folder: run_ga(ctx.problem, ctx.instance, cfg, dataset_folder=folder),
        )
    except Exception as exc:
        raise AlgorithmExecutionError(f"Genetic Algorithm execution failed: {exc}") from exc

    if ga_result.best_schedule is None:
        raise InvalidScheduleError("Genetic Algorithm returned best_schedule=None.")

    evaluation = evaluate_schedule(ga_result.best_schedule, ctx.instance)
    if evaluation["status"] == "invalid_candidate":
        raise InvalidScheduleError(
            f"Genetic Algorithm produced an invalid candidate schedule: "
            f"{evaluation['hard_constraints'].get('errors')}"
        )

    daily_limit = (ga_result.best_individual.fitness_result or {}).get(
        "application_constraints", {}
    )
    feasible = evaluation["feasible"] and (
        daily_limit.get("violation_count", 0) == 0
    )
    metrics = {"generations_run": ga_result.generations_run}
    if daily_limit.get("enabled"):
        metrics.update({
            "max_matches_per_team_per_day_limit": daily_limit["limit"],
            "max_matches_per_team_per_day_observed": daily_limit["maximum_observed"],
            "max_matches_per_team_per_day_violations": daily_limit["violation_count"],
        })

    return AlgorithmExecutionResult(
        algorithm_name="GeneticAlgorithm",
        succeeded=True,
        best_schedule=ga_result.best_schedule,
        fitness=evaluation["fitness"],
        feasible=feasible,
        hard_constraints=evaluation["hard_constraints"],
        soft_penalty=evaluation["soft_penalty"],
        soft_components=evaluation["soft_components"],
        fitness_result=evaluation["fitness_result"],
        execution_time=ga_result.execution_time,
        optimization_history=_serialize_history(ga_result.history),
        algorithm_config=asdict(cfg),
        metrics=metrics,
        raw_result=ga_result,
    )


def run_memetic_algorithm(
    source: str | Path | Mapping[str, Any] | SchedulingContext | None = None,
    config: MAConfig | Mapping[str, Any] | None = None,
    **overrides: Any,
) -> AlgorithmExecutionResult:
    """Execute the original Memetic Algorithm with validated configuration."""
    ctx = _resolve_inputs(source)
    cfg = build_ma_config(config, **overrides)

    try:
        ma_result: MAResult = _run_with_optional_ref_dir(
            ctx,
            lambda folder: run_ma(ctx.problem, ctx.instance, cfg, dataset_folder=folder),
        )
    except Exception as exc:
        raise AlgorithmExecutionError(f"Memetic Algorithm execution failed: {exc}") from exc

    if ma_result.best_schedule is None:
        raise InvalidScheduleError("Memetic Algorithm returned best_schedule=None.")

    evaluation = evaluate_schedule(ma_result.best_schedule, ctx.instance)
    if evaluation["status"] == "invalid_candidate":
        raise InvalidScheduleError(
            f"Memetic Algorithm produced an invalid candidate schedule: "
            f"{evaluation['hard_constraints'].get('errors')}"
        )

    return AlgorithmExecutionResult(
        algorithm_name="MemeticAlgorithm",
        succeeded=True,
        best_schedule=ma_result.best_schedule,
        fitness=evaluation["fitness"],
        feasible=evaluation["feasible"],
        hard_constraints=evaluation["hard_constraints"],
        soft_penalty=evaluation["soft_penalty"],
        soft_components=evaluation["soft_components"],
        fitness_result=evaluation["fitness_result"],
        execution_time=ma_result.execution_time,
        optimization_history=_serialize_history(ma_result.history),
        algorithm_config=asdict(cfg),
        metrics={
            "generations_run": ma_result.generations_run,
            "ls_history": copy.deepcopy(ma_result.ls_history),
            "total_evaluations": ma_result.total_evaluations,
            "ls_evaluations": ma_result.ls_evaluations,
            "ls_improvements": ma_result.ls_improvements,
            "ls_calls": ma_result.ls_calls,
        },
        raw_result=ma_result,
    )


__all__ = [
    "AlgorithmExecutionError",
    "AlgorithmExecutionResult",
    "BACKEND_ROOT",
    "BackendAPIError",
    "DEFAULT_DATASET_PATH",
    "GAConfig",
    "GAResult",
    "Instance",
    "InstanceDataError",
    "InvalidConfigurationError",
    "InvalidScheduleError",
    "MAConfig",
    "MAResult",
    "ProblemConstructionError",
    "SchedulingContext",
    "build_ga_config",
    "build_ma_config",
    "build_scheduling_problem",
    "evaluate_legacy_feasibility",
    "evaluate_schedule",
    "evaluate_schedule_fitness",
    "evaluate_soft_objectives",
    "get_default_ga_config",
    "get_default_ma_config",
    "inspect_dataset",
    "load_default_dataset",
    "load_external_dataset",
    "load_scheduling_instance",
    "prepare_scheduling_context",
    "run_genetic_algorithm",
    "run_greedy",
    "run_memetic_algorithm",
    "validate_dataset",
    "validate_schedule_feasibility",
]
