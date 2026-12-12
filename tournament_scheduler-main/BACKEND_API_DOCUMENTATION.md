# TournaPro Backend Integration API Documentation (Phase 1)

## Overview

`backend_api.py` provides a clean, Streamlit-independent Python integration layer over the existing TournaPro scheduling engine inside `tournament_scheduler-main/`.

Design principles:
- **Zero algorithm duplication**: All scheduling runs delegate directly to `greedy_baseline.generate_greedy_schedule`, `genetic_algorithm.run_ga`, and `memetic_algorithm.run_ma`.
- **Official evaluation reuse**: All validation and scoring delegate directly to `data_loader.validate_dataset`, `scheduling.load_instance`, `scheduling.validate`, `scheduling.fitness`, `scheduling.objectives.evaluate_soft`, and `feasibility.validate_schedule`.
- **Import safety**: Importing `backend_api` executes no algorithms, loads no datasets, writes no files, and prints nothing to stdout.
- **Strict validation**: Invalid datasets, missing paths, and unknown/misspelled configuration parameters are rejected with explicit exceptions or structured error payloads rather than silently ignored.

---

## Dependencies & Runtime Environment

- **Python**: 3.10+ (verified on Python 3.12.10).
- **Required runtime library**: `pandas>=2.2,<4` (see `requirements.txt`).
- **Standard library**: `dataclasses`, `datetime`, `difflib`, `json`, `math`, `pathlib`, `tempfile`, `time`, `zoneinfo`.
- **Optional libraries**:
  - `matplotlib`: optional for `genetic_algorithm.plot_fitness_history` and `memetic_algorithm.plot_ma_history` (not required by `backend_api.py`).
  - `pytest>=8,<9`: listed in `requirements.txt` for running the pytest-annotated tests (`tests/test_scheduling_api.py`, `tests/test_genetic_algorithm.py`, `tests/test_attainable_range.py`); `tests/test_backend_api.py` uses Python's built-in `unittest` and requires no third-party test runner.

---

## Exceptions

| Exception | Inherits From | Raised When |
|---|---|---|
| `BackendAPIError` | `Exception` | Base class for API-specific errors. |
| `InvalidConfigurationError` | `ValueError`, `BackendAPIError` | Unknown, misspelled, or out-of-range GA/MA configuration parameters, or wrong config class passed. |
| `ProblemConstructionError` | `RuntimeError`, `BackendAPIError` | `problem_model.build_problem(data)` fails unexpectedly. |
| `AlgorithmExecutionError` | `RuntimeError`, `BackendAPIError` | Underlying algorithm execution raises an unexpected runtime error. |
| `InvalidScheduleError` | `ValueError`, `BackendAPIError` | An executed algorithm returns `None` (GA/MA) or a schedule rejected as `invalid_candidate` by `scheduling.validate`. |
| `InstanceDataError` | `ValueError` (from `scheduling.instance`) | Dataset violates structural or configuration rules checked by `scheduling.load_instance`. |
| `FileNotFoundError` / `NotADirectoryError` | Built-in | Dataset directory or required files (`teams.csv`, `matches.csv`, `venues.csv`, `time_slots.csv`, `team_availability.csv`, `venue_availability.csv`, `preferences.csv`, `config.json`) are missing. |

---

## Data Containers

### `SchedulingContext`
Dataclass holding validated inputs ready for repeated algorithm runs or evaluations:
- `dataset_path: Optional[Path]` — resolved folder path if loaded from disk, or `None` if constructed from an in-memory dictionary.
- `data: dict[str, Any]` — DataFrames (`teams`, `matches`, `venues`, `time_slots`, `team_availability`, `venue_availability`, `preferences`, optional `feasible_schedule`) plus `config` dict. **Not JSON-serializable** (contains `pd.DataFrame` objects).
- `problem: dict[str, Any]` — output of `problem_model.build_problem(data)`. Contains tuple-keyed dictionaries (`team_availability`, `venue_availability`) that are **not directly JSON-serializable**.
- `instance: Instance` — immutable `scheduling.Instance` dataclass containing `datetime.date`, `datetime.time`, `frozenset`, and tuple-keyed dictionaries (**not directly JSON-serializable**).
- `metadata: dict[str, Any]` — JSON-serializable summary metadata.

### `AlgorithmExecutionResult`
Dataclass returned by `run_greedy`, `run_genetic_algorithm`, and `run_memetic_algorithm`:
- `algorithm_name: str` — `"GreedyBaseline"`, `"GeneticAlgorithm"`, or `"MemeticAlgorithm"`.
- `succeeded: bool` — `True` when a schedule was produced; `False` if Greedy returned `None`.
- `best_schedule: Optional[list[dict[str, Any]]]` — list of match assignment dictionaries (`match_id`, `team_a`, `team_b`, `round`, `date`, `slot_id`, `venue_id`), or `None`.
- `fitness: Optional[float]` — official weighted fitness `100 * H_total + S` (lower is better), or `None` if unavailable.
- `feasible: bool` — `True` iff `H_total == 0` and candidate is valid.
- `hard_constraints: Optional[dict[str, Any]]` — exact output of `scheduling.validate(best_schedule, instance)`.
- `soft_penalty: Optional[float]` — `S` in `[0, 1]`.
- `soft_components: Optional[dict[str, float]]` — `{"S1": float, "S2": float, "S3": float}`.
- `fitness_result: Optional[dict[str, Any]]` — exact output of `scheduling.fitness(best_schedule, instance)`.
- `execution_time: float` — elapsed wall-clock seconds.
- `optimization_history: list[dict[str, Any]]` — per-generation records (with non-finite `inf` values converted to `None`); empty list for Greedy.
- `algorithm_config: dict[str, Any]` — dictionary of resolved GA/MA configuration values; `{}` for Greedy.
- `metrics: dict[str, Any]` — algorithm-specific metrics actually computed by the original implementation:
  - Greedy: `{}`
  - GA: `{"generations_run": int}`
  - MA: `{"generations_run": int, "ls_history": list[dict], "total_evaluations": int, "ls_evaluations": int, "ls_improvements": int, "ls_calls": int}`
- `raw_result: Any` — original `GAResult` or `MAResult` dataclass instance (`None` for Greedy). **Not directly JSON-serializable**; call `.to_dict()` for a JSON-friendly dictionary.

`AlgorithmExecutionResult.to_dict() -> dict[str, Any]` returns a JSON-serializable copy omitting `raw_result` and converting non-finite fitness values to `None`.

---

## Public Functions

### 1. Dataset Management

#### `load_default_dataset() -> dict[str, Any]`
Loads and validates the bundled default dataset (`DEFAULT_DATASET_PATH = <backend_root>/dataset`).
- **Returns**: Validated dataset dictionary (`data_loader.load_dataset` structure).
- **Raises**: `FileNotFoundError`, `ValueError`, `InstanceDataError`.

#### `load_external_dataset(dataset_path: str | Path) -> dict[str, Any]`
Loads and validates an external dataset directory (supports absolute paths or paths relative to CWD / backend root).
- **Parameters**: `dataset_path` (`str | Path`, must not be `None` or empty).
- **Returns**: Validated dataset dictionary.
- **Raises**: `ValueError`, `FileNotFoundError`, `NotADirectoryError`, `InstanceDataError`.

#### `validate_dataset(dataset_or_path: str | Path | Mapping[str, Any], *, raise_on_error: bool = False) -> dict[str, Any]`
Validates either a dataset directory path or an already-loaded dataset dictionary. Both input types execute the exact same validation pipeline: `data_loader.validate_dataset` followed by `scheduling.load_instance` (dictionary inputs are serialized to a temporary directory for `load_instance`).
- **Parameters**:
  - `dataset_or_path`: folder path (`str | Path`) or dataset dictionary (`Mapping[str, Any]`).
  - `raise_on_error`: if `True`, re-raises validation/IO errors; if `False` (default), returns `{"valid": False, ...}`.
- **Returns**: `{"valid": bool, "source_type": "folder" | "dict", "errors": list[str], "error_type": str | None, "metadata": dict | None}`.

#### `inspect_dataset(dataset_or_path: str | Path | Mapping[str, Any]) -> dict[str, Any]`
Validates the dataset and returns its metadata dictionary (`num_teams`, `num_matches`, `num_venues`, `num_slots`, `num_dates`, `num_preferences`, `dates`, `date_range`, `has_reference_schedule`, `fixed_rounds`, `round_dates_fixed`, `preference_evaluation`, `preference_mode`, `s1_mode`, `s1_target_factor`, `team_ids`, `venue_ids`, `slot_ids`, `config`, `source_path`).
- **Raises**: Same validation/IO exceptions as `validate_dataset(..., raise_on_error=True)`.

---

### 2. Problem Construction

#### `load_scheduling_instance(dataset_or_path: str | Path | Mapping[str, Any] = DEFAULT_DATASET_PATH) -> Instance`
Loads and returns the official immutable `scheduling.Instance` from a folder path or dataset dictionary.

#### `build_scheduling_problem(dataset_or_path: str | Path | Mapping[str, Any] = DEFAULT_DATASET_PATH) -> dict[str, Any]`
Validates inputs and builds the problem dictionary via `problem_model.build_problem(data)`.

#### `prepare_scheduling_context(dataset_or_path: str | Path | Mapping[str, Any] | None = None) -> SchedulingContext`
Loads, validates, and constructs `data`, `problem`, `instance`, and `metadata` in one `SchedulingContext`. Defaults to `DEFAULT_DATASET_PATH` when `None`.
- **Raises**: `TypeError`, `FileNotFoundError`, `NotADirectoryError`, `ValueError`, `InstanceDataError`, `ProblemConstructionError`.

---

### 3. Configuration Inspection & Validation

#### `get_default_ga_config() -> dict[str, Any]`
Returns default `GAConfig` fields (`population_size=100`, `num_elites=2`, `max_generations=200`, `tournament_size=3`, `crossover_prob=0.8`, `mutation_prob=0.1`, `early_stopping_patience=50`, `random_seed=42`, `verbose=True`).

#### `get_default_ma_config() -> dict[str, Any]`
Returns default `MAConfig` fields (inherits all `GAConfig` defaults plus `ls_strategy="first"`, `ls_max_evals=150`, `ls_patience=60`, `ls_best_sample_size=25`, `ls_evals_per_generation=600`, `ls_top_infeasible=5`, `ls_on_initial_population=True`, `use_reference_seed=True`, `max_time_seconds=None`).

#### `build_ga_config(config: GAConfig | Mapping[str, Any] | None = None, **overrides: Any) -> GAConfig`
Constructs a `GAConfig` while preserving defaults and rejecting unknown/misspelled keys or invalid value ranges with `InvalidConfigurationError` (including close-match hints).

#### `build_ma_config(config: MAConfig | Mapping[str, Any] | None = None, **overrides: Any) -> MAConfig`
Constructs an `MAConfig` while preserving defaults and rejecting unknown/misspelled keys or invalid value ranges with `InvalidConfigurationError`.

---

### 4. Algorithm Execution

All execution functions accept `source: str | Path | Mapping[str, Any] | SchedulingContext | None = None` (defaulting to the bundled default dataset when `None`).

#### `run_greedy(source=None) -> AlgorithmExecutionResult`
Delegates to `greedy_baseline.generate_greedy_schedule(ctx.problem)`. If Greedy returns `None`, returns `AlgorithmExecutionResult(succeeded=False, best_schedule=None, ...)`.

#### `run_genetic_algorithm(source=None, config=None, **overrides) -> AlgorithmExecutionResult`
Validates `GAConfig` via `build_ga_config(config, **overrides)` and delegates to `genetic_algorithm.run_ga(...)`.

#### `run_memetic_algorithm(source=None, config=None, **overrides) -> AlgorithmExecutionResult`
Validates `MAConfig` via `build_ma_config(config, **overrides)` and delegates to `memetic_algorithm.run_ma(...)`.

---

### 5. Schedule Evaluation

#### `validate_schedule_feasibility(schedule, instance) -> dict[str, Any]`
Calls `scheduling.validate(schedule, instance)`.
- **Note on violation granularity**: `scheduling.validate` returns aggregate counts (`H1`–`H6`, `H_total`, `H6_shortfall_hours`, `feasible`, `status`) and summary strings in `errors` (e.g., `"H1 has 2 violation(s)"`), not per-match violation records.

#### `evaluate_legacy_feasibility(schedule, problem) -> dict[str, Any]`
Calls `feasibility.validate_schedule(schedule, problem)`. Returns `{"feasible": bool, "violations": list[dict]}` with per-violation detail dictionaries (`missing_match`, `duplicate_match`, `unknown_match`, `team_unavailable`, `venue_unavailable`, `team_overlap`, `rest_violation`, `venue_overlap`).

#### `evaluate_schedule_fitness(schedule, instance, weights=None, preference_mode=None, s1_mode=None, s1_target_factor=None, auto_normalize_weights=False) -> dict[str, Any]`
Calls `scheduling.fitness(...)` directly (`LAMBDA=100.0`, default weights `S1=0.40, S2=0.30, S3=0.30`).

#### `evaluate_soft_objectives(schedule, instance, preference_mode=None, s1_mode=None, s1_target_factor=None) -> dict[str, float]`
Calls `scheduling.objectives.evaluate_soft(...)` directly.

#### `evaluate_schedule(schedule, instance, *, weights=None, preference_mode=None, s1_mode=None, s1_target_factor=None, auto_normalize_weights=False) -> dict[str, Any]`
Convenience wrapper calling both `scheduling.validate` and `scheduling.fitness` on the same schedule.

---

## Future Integration Notes (Phase 2)

1. **JSON Serialization**: When passing results across a web/UI boundary, convert `AlgorithmExecutionResult` via `.to_dict()`. Do not attempt to serialize `SchedulingContext.instance`, `SchedulingContext.data`, `SchedulingContext.problem`, or `AlgorithmExecutionResult.raw_result` directly with `json.dumps` because they contain `Instance`, `pd.DataFrame`, `datetime.date`/`time`, `frozenset`, tuple-keyed dicts, and `GAResult`/`MAResult` objects.
2. **Observed Frontend Prototype (`streamlit_app/`) Considerations (Not Modified in Phase 1)**:
   - `streamlit_app/data.py` and `streamlit_app/views/generate.py` currently use static seed data and a simulated progress loop (`time.sleep`), with no backend calls.
   - `streamlit_app/views/upload.py` currently parses a single CSV (or a ZIP containing one CSV), whereas the Backend dataset schema requires 7 CSV files plus `config.json`.
   - `streamlit_app/views/settings.py` defines UI parameters (`s_pop`, `s_gen`, `s_mut`, `s_local`, and four objective weights `w_rest`, `w_venue`, `w_slot`, `w_compact`) that will need explicit Phase 2 mapping to `GAConfig`/`MAConfig` (`mutation_prob = s_mut / 100.0`, `ls_evals_per_generation`, etc.) and the backend's three soft objectives (`S1`, `S2`, `S3`).
   - Calling `backend_api` from `streamlit_app/` requires adding `tournament_scheduler-main/` to `sys.path`; `backend_api` handles relative dataset path resolution automatically regardless of CWD.
