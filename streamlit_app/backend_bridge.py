"""Centralized bridge between the New GUI frontend and the scheduling backend.

All backend import-path handling and scheduling-context initialization live here,
so individual Streamlit pages never manipulate ``sys.path`` or import backend
modules directly.

This module only *imports* the existing backend API. It never modifies any
backend module or scheduling algorithm, and importing it has no side effects.
"""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import sys
import tempfile
import uuid
import zipfile
from collections.abc import Mapping
from dataclasses import asdict
from datetime import date, time, timedelta
from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd

# The backend lives next to the Streamlit app inside the canonical New GUI
# project, so the path is resolved relatively and never points at a copy of the
# project (Old GUI, duplicate extractions, ...).
_BACKEND_DIR = (Path(__file__).resolve().parent.parent / "tournament_scheduler-main").resolve()

if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

try:
    import backend_api
    _IMPORT_ERROR: Exception | None = None
except Exception as exc:  # keep the app importable even if the backend is missing
    backend_api = None
    _IMPORT_ERROR = exc


def backend_dir() -> Path:
    """Return the canonical backend directory this bridge resolves to."""
    return _BACKEND_DIR


def get_backend_api():
    """Return the imported ``backend_api`` module or raise a clear error."""
    if backend_api is None:
        raise RuntimeError(f"Backend API unavailable at '{_BACKEND_DIR}': {_IMPORT_ERROR}")
    return backend_api


def _session_get(session: Any, key: str, default: Any = None) -> Any:
    """Read a key from a dict-like session (``st.session_state`` or a plain dict)."""
    try:
        return session[key]
    except (KeyError, TypeError):
        return default


def bootstrap_backend(session: Any, force: bool = False) -> str:
    """Load, validate and cache the default scheduling context in *session*.

    Idempotent: once ``backend_status`` is ``ready`` and a context is cached, a
    repeated call returns immediately without rebuilding anything, which keeps
    Streamlit reruns cheap. It never runs Greedy/GA/MA and never creates or
    overwrites a dataset. ``session`` is any mapping supporting ``[]`` access
    (``st.session_state`` or a plain dict), which keeps this testable without
    Streamlit. Returns the resulting status: ``"ready"`` or ``"failed"``.
    """
    if not force and _session_get(session, "backend_status") == "ready" \
            and _session_get(session, "backend_context") is not None:
        return "ready"

    session["backend_status"] = "initializing"
    session["backend_error"] = None
    try:
        context, validation, _metadata = build_default_context()
    except Exception as exc:
        session["backend_status"] = "failed"
        session["backend_error"] = str(exc)
        session["backend_context"] = None
        session["backend_validation"] = None
        return "failed"

    session["backend_context"] = context
    session["backend_validation"] = validation
    session["backend_status"] = "ready"
    return "ready"


def build_default_context() -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Load, validate, and prepare the real default backend dataset.

    Returns ``(context, validation, metadata)``. Raises if any step fails.
    """
    api = get_backend_api()
    dataset_path = api.DEFAULT_DATASET_PATH

    validation = api.validate_dataset(dataset_path)
    if not validation.get("valid"):
        errors = "; ".join(validation.get("errors") or ["unknown validation error"])
        raise RuntimeError(f"Default dataset failed backend validation: {errors}")

    context = api.prepare_scheduling_context()
    return context, validation, context.metadata


def required_dataset_filenames() -> set[str]:
    """Filenames every dataset folder must contain, derived from the backend loader."""
    api = get_backend_api()
    return {f"{name}.csv" for name in api.CSV_FILES} | {"config.json"}


def build_context_from_directory(dataset_path: str | Path) -> tuple[Any | None, dict[str, Any]]:
    """Validate a dataset directory and, when valid, prepare its scheduling context.

    Returns ``(context, validation)``; ``context`` is ``None`` when validation
    fails. Raises if validation passes but context preparation itself fails.
    """
    api = get_backend_api()
    validation = api.validate_dataset(dataset_path)
    if not validation.get("valid"):
        return None, validation
    context = api.prepare_scheduling_context(dataset_path)
    return context, validation


def build_context_from_dataset(data: dict[str, Any]) -> tuple[Any | None, dict[str, Any]]:
    """Validate an in-memory dataset dictionary and prepare its context.

    Mirrors :func:`build_context_from_directory` but for a dataset built from
    DataFrames plus a ``config`` dict (used by the Create workflow later).
    """
    api = get_backend_api()
    validation = api.validate_dataset(data)
    if not validation.get("valid"):
        return None, validation
    context = api.prepare_scheduling_context(data)
    return context, validation


# --- Algorithm configuration -------------------------------------------------


def default_ga_config() -> dict[str, Any]:
    return get_backend_api().get_default_ga_config()


def default_ma_config() -> dict[str, Any]:
    return get_backend_api().get_default_ma_config()


def build_ga_config(overrides: dict[str, Any] | None = None):
    """Build a validated ``GAConfig`` from user overrides (defaults preserved)."""
    return get_backend_api().build_ga_config(None, **(overrides or {}))


def build_ma_config(overrides: dict[str, Any] | None = None):
    """Build a validated ``MAConfig`` from user overrides (defaults preserved)."""
    return get_backend_api().build_ma_config(None, **(overrides or {}))


# --- Algorithm execution -----------------------------------------------------


def run_greedy(context):
    return get_backend_api().run_greedy(context)


def run_genetic(context, config):
    return get_backend_api().run_genetic_algorithm(context, config)


def run_memetic(context, config):
    return get_backend_api().run_memetic_algorithm(context, config)


# --- Algorithm selection & real execution ------------------------------------
#
# The New GUI offers a small set of decisions. Each one maps to the exact
# backend algorithm(s) it stands for; an unknown choice is refused instead of
# being silently replaced with a default, and only the selected algorithm(s) are
# ever executed. Greedy runs with its own backend defaults and never receives a
# GA/MA parameter.

ALGORITHM_CHOICES: dict[str, list[str]] = {
    "Greedy": ["GreedyBaseline"],
    "GA": ["GeneticAlgorithm"],
    "MA": ["MemeticAlgorithm"],
    "BOTH": ["GreedyBaseline", "GeneticAlgorithm", "MemeticAlgorithm"],
}

ALGORITHM_LABELS: dict[str, str] = {
    "GreedyBaseline": "Greedy baseline",
    "GeneticAlgorithm": "Genetic Algorithm",
    "MemeticAlgorithm": "Memetic Algorithm",
}

# Frontend search controls (and their UI defaults) translated into backend
# configuration below.
_SEARCH_DEFAULTS = {"s_pop": 80, "s_gen": 120, "s_mut": 12, "s_local": 25}


class UnsupportedAlgorithmError(ValueError):
    """Raised when a selection carries no supported backend algorithm."""


def _control(values: Any, key: str) -> Any:
    """Read a frontend search control, falling back to its UI default."""
    value = _session_get(values, key, None)
    return _SEARCH_DEFAULTS[key] if value is None else value


def algorithms_for_selection(code: Any) -> list[str]:
    """Return the backend algorithm names a selection stands for.

    An unknown/empty code raises :class:`UnsupportedAlgorithmError`, so no
    algorithm is ever silently substituted.
    """
    names = ALGORITHM_CHOICES.get(code)
    if not names:
        supported = ", ".join(sorted(ALGORITHM_CHOICES))
        raise UnsupportedAlgorithmError(
            f"'{code}' is not a supported algorithm selection. Supported selections: {supported}."
        )
    return list(names)


def ga_overrides(values: Any) -> dict[str, Any]:
    """Translate the frontend search controls into GA config overrides.

    ``s_mut`` is a percentage in the UI while the backend expects a decimal
    mutation probability, so it is divided by 100 exactly once, here.
    """
    overrides = {
        "population_size": int(_control(values, "s_pop")),
        "max_generations": int(_control(values, "s_gen")),
        "mutation_prob": float(_control(values, "s_mut")) / 100.0,
    }
    if _session_get(values, "pref_max_on", False):
        daily_limit = _session_get(values, "pref_max", None)
        if daily_limit is None:
            raise ValueError("Maximum matches per team per day is enabled but unset.")
        overrides["max_matches_per_team_per_day"] = daily_limit
    else:
        overrides["max_matches_per_team_per_day"] = None
    return overrides


def ma_overrides(values: Any) -> dict[str, Any]:
    """Translate the frontend search controls into MA config overrides.

    ``s_local`` (local-search frequency, a percentage) maps onto the backend's
    per-generation local-search budget ``ls_evals_per_generation``, scaled
    against that field's own backend default so 100% equals the full default
    budget and 0% disables the per-generation refinement.
    """
    overrides = ga_overrides(values)
    overrides.pop("max_matches_per_team_per_day", None)
    default_budget = int(default_ma_config().get("ls_evals_per_generation") or 0)
    overrides["ls_evals_per_generation"] = int(round(
        default_budget * float(_control(values, "s_local")) / 100.0))
    return overrides


def _config_for(name: str, values: Any):
    """Build the effective backend config for one backend algorithm.

    Greedy returns ``None`` so it keeps its own defaults and is never handed a
    GA/MA setting. Building through the real builders validates the values, so an
    invalid configuration raises instead of being passed to the backend.
    """
    if name == "GreedyBaseline":
        return None
    if name == "GeneticAlgorithm":
        return build_ga_config(ga_overrides(values))
    if name == "MemeticAlgorithm":
        return build_ma_config(ma_overrides(values))
    raise UnsupportedAlgorithmError(f"No backend runner is available for '{name}'.")


def selection_configs(session: Any, algorithm: Any = None) -> tuple[list[str], dict[str, Any]]:
    """Return ``(algorithm names, effective configs)`` for the active selection.

    Configs are the validated objects/factories actually passed to the backend;
    the selection code is resolved without substitution.
    """
    code = algorithm if algorithm is not None else _session_get(session, "algorithm")
    names = algorithms_for_selection(code)
    return names, {name: _config_for(name, session) for name in names}


def validate_selection(session: Any, algorithm: Any = None) -> list[str]:
    """Return human-readable validation errors for the active selection.

    An empty list means the selection is supported and its effective
    configuration is valid, so it is safe to execute. Validation runs the very
    same config builders used for execution, so what is validated is exactly
    what would be passed to the backend. Greedy produces no config and is
    therefore always valid.
    """
    code = algorithm if algorithm is not None else _session_get(session, "algorithm")
    try:
        names = algorithms_for_selection(code)
    except UnsupportedAlgorithmError as exc:
        return [str(exc)]
    errors: list[str] = []
    for name in names:
        try:
            _config_for(name, session)
        except Exception as exc:
            errors.append(f"{ALGORITHM_LABELS.get(name, name)}: {exc}")
    return errors


def _run_one(name: str, context: Any, config: Any):
    if name == "GreedyBaseline":
        return run_greedy(context)
    if name == "GeneticAlgorithm":
        return run_genetic(context, config)
    if name == "MemeticAlgorithm":
        return run_memetic(context, config)
    raise UnsupportedAlgorithmError(f"No backend runner is available for '{name}'.")


def greedy_dataset_blocker(context: Any) -> str | None:
    """Return why the Greedy baseline cannot schedule *context*, or ``None``.

    Two known Greedy limitations (verified against the backend, and not shared
    by GA/MA) are checked before running, so the user gets a clear reason
    instead of a generic "no usable schedule":

    * **Odd team counts.** Greedy generates its own rounds without bye padding,
      so its round numbering disagrees with the dataset for an odd number of
      teams and the schedule is rejected. GA/MA reconcile rounds from the
      instance and do support odd counts.
    * **Calendar span.** Greedy advances the calendar by two days per round, so
      ``rounds`` rounds need at least ``2 * rounds - 1`` days (the last round is
      reached at index ``2 * (rounds - 1)``).

    Everything is derived from the prepared backend context and nothing is
    defaulted: if the context does not expose the expected structures, the
    dataset is left to the normal execution path (``None``) rather than being
    blocked on a guess.
    """
    instance = getattr(context, "instance", None)
    if instance is None:
        return None
    try:
        team_count = len(instance.teams)
        rounds = len({m.round_id for m in instance.matches.values()
                      if getattr(m, "round_id", None) is not None})
        span = len(instance.dates)
    except (AttributeError, TypeError):
        return None

    if team_count and team_count % 2 == 1:
        return (f"The Greedy baseline does not support an odd number of teams ({team_count}): "
                "its round numbering does not match this dataset. Use an even number of teams, or "
                "select the Genetic Algorithm or Memetic Algorithm, which do support this dataset.")

    if rounds and span < 2 * rounds - 1:
        required = 2 * rounds - 1
        return (f"The tournament window is too short for the Greedy baseline: {rounds} rounds need "
                f"at least {required} calendar days, but the window has {span}. Widen the date range "
                "in the Dates step, or select the Genetic Algorithm or Memetic Algorithm.")

    return None


def _new_run_id(counter: int) -> str:
    return f"run-{counter:04d}-{uuid.uuid4().hex[:8]}"


def request_generation(session: Any) -> None:
    """Mark that the user explicitly asked to generate a schedule."""
    session["gen_requested"] = True


def consume_generation_request(session: Any) -> bool:
    """Return ``True`` exactly once per explicit request, then clear it.

    Clearing the flag on the first call is what keeps a Streamlit rerun from
    executing the algorithm a second time.
    """
    if _session_get(session, "gen_requested"):
        session["gen_requested"] = False
        return True
    return False


def current_results(session: Any) -> dict[str, Any] | None:
    """Return the stored run outcome, or ``None`` when it is stale/missing.

    Results are tied to the dataset they were produced from, so switching
    datasets makes the stored results stale rather than "current".
    """
    results = _session_get(session, "results")
    if results and results.get("dataset_key") == _session_get(session, "dataset_key"):
        return results
    return None


# --- Results display mapping (Phase 4B) --------------------------------------
#
# Stored backend schedule rows carry identifiers (``team_a``/``team_b``, an ISO
# ``date``, ``slot_id`` and ``venue_id``), while the Results table shows human
# values. Resolution uses the *active* context's own dataset tables, and any
# identifier that cannot be resolved is reported as :data:`UNAVAILABLE` — a value
# is never invented. Nothing here executes an algorithm or touches a backend file.

DISPLAY_COLUMNS = ("Match", "Team A", "Team B", "Date", "Time", "Venue", "Court")

# Internal, non-displayed identifier carried alongside each display row. The
# backend models every court as its own ``venue_id``, so this is the only value
# that can distinguish two courts of the same venue. It is never a visible
# column and never reaches the rendered tables or the CSV export.
VENUE_ID_FIELD = "_venue_id"


def format_metric(value: Any) -> str:
    """Render a metric value, keeping a genuine ``0`` and flagging ``None``."""
    if value is None:
        return UNAVAILABLE
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (int, float)):
        return f"{value:,.2f}".rstrip("0").rstrip(".")
    return str(value)


def format_seconds(value: Any) -> str:
    """Render a duration in seconds; ``None`` is reported as unavailable."""
    if value is None:
        return UNAVAILABLE
    try:
        return f"{float(value):.2f} s"
    except (TypeError, ValueError):
        return str(value)


def format_display_date(value: Any) -> str:
    """Render a backend date (ISO string or ``date``) as a readable label."""
    if isinstance(value, date):
        return value.strftime("%a, %b %d, %Y")
    if isinstance(value, str):
        text = value.strip()
        try:
            return date.fromisoformat(text).strftime("%a, %b %d, %Y")
        except ValueError:
            return text or UNAVAILABLE
    return UNAVAILABLE


def _display_lookups(context: Any) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Identifier→label maps built from the active context's dataset tables."""
    data = getattr(context, "data", None) or {}

    def column(table_name: str, key_col: str, value_col: str) -> dict[str, str]:
        table = data.get(table_name)
        if table is None:
            return {}
        try:
            return {str(k): str(v) for k, v in zip(table[key_col], table[value_col])}
        except (KeyError, TypeError):
            return {}

    return (column("teams", "team_id", "team_name"),
            column("time_slots", "slot_id", "start_time"),
            column("venues", "venue_id", "venue_name"))


def _display_cell(value: Any, lookup: Mapping[str, str]) -> str:
    if value is None or value == "":
        return UNAVAILABLE
    return lookup.get(str(value), UNAVAILABLE)


def _sortable_date(value: Any) -> str:
    if isinstance(value, date):
        return value.isoformat()
    return str(value) if isinstance(value, str) else ""


def schedule_display_rows(context: Any, best_schedule: Any) -> list[dict[str, str]]:
    """Map backend schedule rows onto the Results display columns.

    ``team_a``/``team_b`` become team names, ``slot_id`` becomes the real start
    time and ``venue_id`` becomes the venue name, all resolved from *context*.
    The backend has no separate court field (each court is its own ``venue_id``),
    so ``Court`` is always reported as :data:`UNAVAILABLE` rather than guessed.
    The raw ``venue_id`` is carried alongside each row under
    :data:`VENUE_ID_FIELD` — an internal, non-displayed value that lets the
    court-conflict check use the backend's own per-court identity. Rows are
    ordered by date then start time, and every unresolvable identifier is shown
    as :data:`UNAVAILABLE`.
    """
    team_names, slot_times, venue_names = _display_lookups(context)
    rows: list[dict[str, Any]] = []
    for row in (best_schedule or []):
        if not isinstance(row, Mapping):
            continue
        slot_id = row.get("slot_id")
        venue_id = row.get("venue_id")
        rows.append({
            "_sort": (_sortable_date(row.get("date")), str(slot_times.get(str(slot_id), ""))),
            "Match": str(row.get("match_id") or UNAVAILABLE),
            "Team A": _display_cell(row.get("team_a"), team_names),
            "Team B": _display_cell(row.get("team_b"), team_names),
            "Date": format_display_date(row.get("date")),
            "Time": _display_cell(slot_id, slot_times),
            "Venue": _display_cell(venue_id, venue_names),
            "Court": UNAVAILABLE,
            VENUE_ID_FIELD: (str(venue_id) if venue_id not in (None, "") else None),
        })
    rows.sort(key=lambda item: item["_sort"])
    return [{key: value for key, value in row.items() if key != "_sort"} for row in rows]


def current_schedule_rows(session: Any, algorithm_name: str) -> list[dict[str, str]] | None:
    """Display rows for one algorithm of the current result, or ``None``.

    ``None`` means there is no current result for the active dataset (or the
    algorithm is not part of it); an empty list means the schedule is genuinely
    empty. This only reads stored state — it never executes an algorithm.
    """
    record = current_results(session)
    if not record:
        return None
    result = (record.get("results") or {}).get(algorithm_name)
    if not result:
        return None
    return schedule_display_rows(_session_get(session, "backend_context"), result.get("best_schedule"))


def _record_attempt(session: Any, record: dict[str, Any]) -> dict[str, Any]:
    session["last_run"] = record
    return record


def execute_selection(session: Any, *, algorithm: Any = None) -> dict[str, Any]:
    """Run the selected algorithm(s) through the real backend and record it.

    This performs a real execution attempt, so it must only be triggered by an
    explicit user action (the Generate button) — never by importing the module
    or by a Streamlit rerun. It requires an active prepared context, executes
    only the selected algorithm(s), and ties the outcome to the active dataset
    key. The run counter and run id are assigned only for a real attempt, and a
    run in which nothing succeeds leaves the previous successful result intact.

    Returns a record describing the attempt (``status`` one of ``no_dataset``,
    ``unsupported_algorithm``, ``invalid_config``, ``succeeded``, ``partial`` or
    ``failed``).
    """
    code = algorithm if algorithm is not None else _session_get(session, "algorithm")
    dataset_key = _session_get(session, "dataset_key")

    context = _session_get(session, "backend_context")
    if context is None:
        return _record_attempt(session, {
            "status": "no_dataset", "algorithm": code, "dataset_key": dataset_key,
            "error": "No active dataset is prepared, so no schedule can be generated."})

    try:
        names, configs = selection_configs(session, code)
    except UnsupportedAlgorithmError as exc:
        return _record_attempt(session, {
            "status": "unsupported_algorithm", "algorithm": code, "dataset_key": dataset_key,
            "error": str(exc)})
    except Exception as exc:  # invalid configuration must prevent execution
        return _record_attempt(session, {
            "status": "invalid_config", "algorithm": code, "dataset_key": dataset_key,
            "error": str(exc)})

    # From here on this is a real execution attempt: assign identity and count it.
    counter = int(_session_get(session, "run_counter", 0) or 0) + 1
    session["run_counter"] = counter
    run_id = _new_run_id(counter)

    started = perf_counter()
    succeeded: dict[str, Any] = {}
    failures: dict[str, str] = {}
    for name in names:
        # Greedy has known dataset limitations (odd team counts, a minimum
        # calendar span) that GA/MA do not share, so the check is applied to
        # Greedy only and never blocks the other selected algorithms.
        if name == "GreedyBaseline":
            blocked = greedy_dataset_blocker(context)
            if blocked:
                failures[name] = blocked
                continue
        try:
            result = _run_one(name, context, configs[name])
        except Exception as exc:
            failures[name] = str(exc)
            continue
        if not getattr(result, "succeeded", False) or getattr(result, "best_schedule", None) is None:
            failures[name] = f"{ALGORITHM_LABELS.get(name, name)} returned no usable schedule."
            continue
        succeeded[name] = result.to_dict()
    duration = perf_counter() - started

    attempt = {
        "dataset_key": dataset_key,
        "dataset_name": _session_get(session, "dataset_name"),
        "run_id": run_id,
        "run_number": counter,
        "algorithm": code,
        "order": names,
        "configs": {name: (asdict(cfg) if cfg is not None else {}) for name, cfg in configs.items()},
        "duration": duration,
        "results": succeeded,
        "failures": failures,
        "status": "succeeded" if succeeded and not failures else "partial" if succeeded else "failed",
    }
    if succeeded:
        # Only a run that produced at least one schedule becomes the current
        # result; a failed run never overwrites the previous successful one.
        session["results"] = attempt
        session["selected_schedule"] = None
    return _record_attempt(session, attempt)


# --- Create-workflow dataset building ----------------------------------------
#
# The Create wizard is turned into a backend-compatible dataset (seven
# DataFrames + a config mapping) using only values the user supplied and
# deterministic transformations of them (round-robin pairings, daily slot
# generation, per-court venue expansion, opening-hours expansion). Nothing here
# is fabricated: unsupported inputs are rejected instead of being converted.

# The backend currently implements a single competition format.
SUPPORTED_CREATE_FORMAT = "Round robin"
_BACKEND_FORMAT = "single_round_robin"
_DAY = timedelta(days=1)
_CSV_FILES = ("teams", "matches", "venues", "time_slots",
              "team_availability", "venue_availability", "preferences")


def _state_value(state: Any, key: str, default: Any = None) -> Any:
    """Read *key* from a mapping-like or attribute-like wizard state object."""
    if isinstance(state, Mapping):
        return state.get(key, default)
    return getattr(state, key, default)


def build_daily_slots(open_time: time, close_time: time, duration: int, buffer: int) -> list[dict]:
    """Derive the global daily time slots between the daily open and close times."""
    step = max(1, int(duration) + int(buffer))
    start = open_time.hour * 60 + open_time.minute
    close = close_time.hour * 60 + close_time.minute
    slots: list[dict] = []
    number = 1
    while start + int(duration) <= close and number <= 60:
        slots.append({
            "slot_id": f"S{number}",
            "slot_number": number,
            "start_time": f"{start // 60:02d}:{start % 60:02d}",
            "duration_minutes": int(duration),
            "_start_min": start,
        })
        start += step
        number += 1
    return slots


def round_robin_rounds(team_ids: list[str]) -> list[list[tuple[str, str]]]:
    """Return rounds of pairings so every team meets every other team once."""
    arr: list[str | None] = list(team_ids)
    if len(arr) % 2:
        arr.append(None)
    n = len(arr)
    rounds: list[list[tuple[str, str]]] = []
    for _ in range(n - 1):
        pairs = []
        for i in range(n // 2):
            a, b = arr[i], arr[n - 1 - i]
            if a is not None and b is not None:
                pairs.append((a, b))
        rounds.append(pairs)
        arr = [arr[0]] + [arr[-1]] + arr[1:-1]
    return rounds


def _calendar(start: date, end: date) -> list[date]:
    days = []
    current = start
    while current <= end:
        days.append(current)
        current += _DAY
    return days


def _venue_minutes(hours: str) -> tuple[int, int]:
    """Parse a venue's 'HH:MM–HH:MM' opening window into minute offsets.

    Unparseable hours yield an empty window (``0, 0``) so the venue is treated
    as never available rather than being credited with invented opening hours.
    """
    normalized = str(hours).replace("–", "-").replace("—", "-")
    try:
        opened, closed = normalized.split("-")
        o = time.fromisoformat(opened.strip())
        c = time.fromisoformat(closed.strip())
        return o.hour * 60 + o.minute, c.hour * 60 + c.minute
    except (ValueError, AttributeError):
        return 0, 0


# --- Availability handling ---------------------------------------------------
#
# The Create wizard's Availability grid cannot be mapped onto the backend model:
#   * its columns are fixed sample labels ("Sat 9" ... "Sun 15") that are NOT
#     derived from the configured dates or the generated time slots, so a column
#     cannot be resolved to a real (date, slot_id) pair;
#   * it offers three states (available / preferred / unavailable), but
#     ``team_availability`` is binary (``is_available`` 0/1) and "preferred"
#     would require a concrete ``slot_id`` for ``preferences.csv``;
#   * it only shows the first six teams and eight columns, leaving every other
#     team/slot unspecified.
# Inventing a mapping would write availability records the user never chose, so
# customization is reported as unsupported and the grid is never translated into
# dataset records. ``team_availability`` is emitted as all-available (no
# restriction), which is neutral and implies no user-defined availability.
AVAILABILITY_MAPPING_SUPPORTED = False
AVAILABILITY_UNSUPPORTED_NOTE = (
    "Team availability is not supported yet. The grid is a preview only and is never applied to the "
    "dataset — every team is treated as available for every generated time slot, and only the venues' "
    "opening hours (Venues step) restrict scheduling."
)


def build_create_dataset(state: Any) -> tuple[dict[str, Any] | None, list[str]]:
    """Build a backend-compatible dataset dictionary from Create-wizard state.

    Returns ``(data, errors)``. ``data`` is ``None`` whenever ``errors`` is
    non-empty, so a partially built dataset is never validated or activated.

    Notes on deliberately conservative mappings:

    * Only ``single_round_robin`` is produced; any other selected format is
      rejected rather than silently converted.
    * The wizard offers fixed UTC offsets, not IANA zone names. A fixed offset
      is never mapped onto an IANA zone, so ``config.timezone`` stays ``None``
      (timezone-free local clock) and the original label is preserved under
      ``config.timezone_label``.
    * The Availability grid cannot be mapped onto the backend model (see
      :data:`AVAILABILITY_MAPPING_SUPPORTED`), so it is never translated into
      availability records. Teams are emitted as available for every generated
      slot — no availability restriction is applied, and no record implies that
      a user-defined availability was applied.
    """
    errors: list[str] = []

    fmt = _state_value(state, "t_format")
    if fmt != SUPPORTED_CREATE_FORMAT:
        errors.append(f"Only single round robin is supported by the backend; "
                      f"the selected format '{fmt}' cannot be created.")

    names = [str(name).strip() for name in (_state_value(state, "teams", []) or []) if str(name).strip()]
    if len(names) < 2:
        errors.append("Add at least two teams before creating the tournament.")

    start = _state_value(state, "d_start")
    end = _state_value(state, "d_end")
    dates = _calendar(start, end) if isinstance(start, date) and isinstance(end, date) and end >= start else []
    if not dates:
        errors.append("The tournament window must contain at least one valid day.")

    open_time = _state_value(state, "d_open")
    close_time = _state_value(state, "d_close")
    duration = int(_state_value(state, "t_duration", 60) or 60)
    buffer = int(_state_value(state, "t_buffer", 0) or 0)
    slots: list[dict] = []
    if isinstance(open_time, time) and isinstance(close_time, time) and close_time > open_time:
        slots = build_daily_slots(open_time, close_time, duration, buffer)
    if not slots:
        errors.append("The daily window is too short for the match duration; widen it in the Dates step.")

    min_rest = (round(float(_state_value(state, "pref_rest", 0) or 0) / 60.0, 4)
                if _state_value(state, "pref_rest_on", False) else 0.0)

    team_ids = [f"T{i + 1:02d}" for i in range(len(names))]

    venue_rows: list[dict] = []
    venue_hours: dict[str, tuple[int, int]] = {}
    for venue in (_state_value(state, "venues", []) or []):
        if not venue.get("available"):
            continue
        courts = int(venue.get("courts", 0) or 0)
        opened, closed = _venue_minutes(venue.get("hours", ""))
        for _ in range(max(0, courts)):
            venue_id = f"V{len(venue_rows) + 1:02d}"
            venue_rows.append({"venue_id": venue_id, "venue_name": str(venue.get("name", "")).strip()})
            venue_hours[venue_id] = (opened, closed)
    if not venue_rows:
        errors.append("At least one available venue (with courts) is required.")

    if errors:
        return None, errors

    rounds = round_robin_rounds(team_ids)
    match_rows: list[dict] = []
    for round_no, pairs in enumerate(rounds, start=1):
        for a, b in pairs:
            match_rows.append({"match_id": f"M{len(match_rows) + 1:03d}", "round": round_no,
                               "team_a": a, "team_b": b})

    # Availability: every team is available for every generated slot (no
    # restriction). The wizard's grid is intentionally NOT read here — see the
    # Availability-handling note above — so no user-selected cell can produce a
    # misleading record.
    team_avail_rows = [
        {"team_id": team_id, "date": day.isoformat(), "slot_id": slot["slot_id"], "is_available": 1}
        for team_id in team_ids for day in dates for slot in slots
    ]

    venue_avail_rows: list[dict] = []
    for venue in venue_rows:
        opened, closed = venue_hours[venue["venue_id"]]
        for day in dates:
            for slot in slots:
                fits = opened <= slot["_start_min"] and slot["_start_min"] + duration <= closed
                venue_avail_rows.append({"venue_id": venue["venue_id"], "date": day.isoformat(),
                                         "slot_id": slot["slot_id"], "is_available": 1 if fits else 0})
    if all(row["is_available"] == 0 for row in venue_avail_rows):
        return None, ["No venue is open for any generated time slot; check the venues' opening hours."]

    tz_label = _state_value(state, "t_tz")
    config = {
        "tournament_format": _BACKEND_FORMAT,
        "num_teams": len(team_ids),
        "num_venues": len(venue_rows),
        "num_slots_per_day": len(slots),
        "num_matches": len(match_rows),
        "num_rounds": len(rounds),
        "calendar_span_days": (dates[-1] - dates[0]).days + 1,
        "match_duration_minutes": duration,
        "rounds_fixed": True,
        "preference_evaluation": "per_team_match",
        "timezone": None,
        "timezone_label": (str(tz_label).strip() or None) if tz_label is not None else None,
        "tournament_start_date": dates[0].isoformat(),
        "tournament_end_date": dates[-1].isoformat(),
        "sport": _state_value(state, "t_sport"),
        "notes": str(_state_value(state, "t_notes", "") or "").strip(),
    }

    data = {
        "teams": pd.DataFrame([{"team_id": tid, "team_name": name, "minimum_rest_hours": min_rest}
                               for tid, name in zip(team_ids, names)]),
        "matches": pd.DataFrame(match_rows),
        "venues": pd.DataFrame(venue_rows),
        "time_slots": pd.DataFrame([{k: v for k, v in slot.items() if not k.startswith("_")} for slot in slots]),
        "team_availability": pd.DataFrame(team_avail_rows),
        "venue_availability": pd.DataFrame(venue_avail_rows),
        "preferences": pd.DataFrame(columns=["team_id", "preferred_slot", "preferred_venue", "preference_weight"]),
        "config": config,
        "feasible_schedule": None,
    }
    return data, []


def dataset_signature(data: Mapping[str, Any]) -> str:
    """Content hash identifying a built dataset, so an unchanged wizard is not re-activated."""
    digest = hashlib.sha256()
    for name in _CSV_FILES:
        digest.update(name.encode())
        digest.update(data[name].to_csv(index=False).encode())
    digest.update(json.dumps(data["config"], sort_keys=True, default=str).encode())
    return digest.hexdigest()


def activate_created_dataset(session: Any, state: Any) -> tuple[bool, str | None]:
    """Build, validate and activate the Create wizard's dataset as the active one.

    ``state`` supplies the wizard values (any mapping- or attribute-like object,
    so the Streamlit session works directly). Returns ``(activated, error)``:

    * ``(True, None)`` – a new dataset was validated and activated.
    * ``(False, None)`` – the wizard is unchanged, so the existing dataset was
      left in place and nothing was rebuilt (keeps reruns cheap).
    * ``(False, "<message>")`` – the dataset could not be produced, validated or
      activated; the previously active dataset is left untouched.
    """
    data, errors = build_create_dataset(state)
    if data is None:
        return False, " ".join(errors)

    signature = dataset_signature(data)
    if _session_get(session, "dataset_source") == "created" \
            and _session_get(session, "created_signature") == signature:
        return False, None

    try:
        context, validation = build_context_from_dataset(data)
    except Exception as exc:
        return False, f"The backend could not prepare this tournament: {exc}"
    if context is None:
        problems = (validation or {}).get("errors") or ["the backend rejected the dataset"]
        return False, "The scheduler rejected this tournament: " + "; ".join(problems)

    name = str(_state_value(state, "t_name", "") or "").strip() or "Created tournament"
    previous_root = _session_get(session, "active_upload_root")
    try:
        activate_dataset(session, context, validation, source="created", name=name, signature=signature)
    except Exception as exc:
        return False, f"The new tournament could not be activated: {exc}"

    cleanup_error = cleanup_upload_root(previous_root)
    if cleanup_error:
        session["upload_notice"] = cleanup_error
    return True, None


# --- Dataset lifecycle -------------------------------------------------------
#
# One clearly identified active dataset is tracked in the session. Results are
# tied to the dataset that produced them (``dataset_key``); switching datasets
# invalidates them so stale results are never reported as the latest run.

ACTIVE_DATASET_KEYS = ("backend_context", "backend_validation", "backend_status", "backend_error",
                       "dataset_source", "dataset_name", "dataset_key",
                       "active_dataset_dir", "active_upload_root", "created_signature")


def new_dataset_key(source: str) -> str:
    """Return a unique identity for a newly activated dataset."""
    return "default" if source == "default" else f"{source}:{uuid.uuid4().hex[:12]}"


# Human-readable labels for the active dataset's origin.
SOURCE_LABELS = {"default": "Bundled default dataset", "uploaded": "Uploaded archive",
                 "created": "Created in setup"}
UNAVAILABLE = "Unavailable"


def active_dataset_summary(session: Any) -> dict[str, Any] | None:
    """Return display values describing the active dataset, or ``None`` when there is none.

    Everything is read from the live session (identity + backend validation
    metadata); missing values are reported as :data:`UNAVAILABLE` rather than
    substituted with sample data. This is the single source of truth the Review
    page renders.
    """
    if _session_get(session, "backend_context") is None:
        return None
    validation = _session_get(session, "backend_validation") or {}
    meta = validation.get("metadata") or {}
    source = _session_get(session, "dataset_source")
    return {
        "source": SOURCE_LABELS.get(source, source or UNAVAILABLE),
        "name": _session_get(session, "dataset_name") or UNAVAILABLE,
        "key": _session_get(session, "dataset_key") or UNAVAILABLE,
        "num_teams": meta.get("num_teams"),
        "num_matches": meta.get("num_matches"),
        "num_venues": meta.get("num_venues"),
        "num_dates": meta.get("num_dates"),
        "num_slots": meta.get("num_slots"),
        "valid": bool(validation.get("valid", False)),
        "has_reference_schedule": bool(meta.get("has_reference_schedule")),
    }


def invalidate_dataset_results(session: Any) -> None:
    """Drop session output derived from a previously active dataset."""
    session["results"] = None
    session["selected_schedule"] = None
    for key in ("up_query", "up_table"):
        try:
            del session[key]
        except (KeyError, TypeError):
            pass


def activate_dataset(session: Any, context: Any, validation: dict[str, Any], *, source: str, name: str,
                     dataset_dir: str | None = None, upload_root: str | None = None,
                     signature: str | None = None) -> str:
    """Make a validated context the active dataset, rolling back on any failure.

    The previous active identity is snapshotted first; if the transition cannot
    be completed it is restored, so a failed activation never leaves the session
    pointing at a half-applied dataset. Returns the new ``dataset_key``.
    """
    snapshot: dict[str, Any] = {}
    for key in ACTIVE_DATASET_KEYS:
        try:
            snapshot[key] = session[key]
        except (KeyError, TypeError):
            pass
    try:
        session["backend_context"] = context
        session["backend_validation"] = validation
        session["backend_status"] = "ready"
        session["backend_error"] = None
        session["dataset_source"] = source
        session["dataset_name"] = name
        session["dataset_key"] = new_dataset_key(source)
        session["active_dataset_dir"] = dataset_dir
        session["active_upload_root"] = upload_root
        session["created_signature"] = signature
    except Exception:
        for key, value in snapshot.items():
            session[key] = value
        raise
    invalidate_dataset_results(session)
    return session["dataset_key"]


# --- Upload-workflow pipeline ------------------------------------------------

UPLOAD_ROOT_PREFIX = "tournapro_upload_"
MAX_ARCHIVE_ENTRIES = 10_000
MAX_UNCOMPRESSED_BYTES = 250 * 1024 * 1024


class UploadError(Exception):
    """Raised when an uploaded archive cannot be turned into a usable dataset."""


def _join_messages(*messages: str | None) -> str | None:
    joined = " ".join(message for message in messages if message)
    return joined or None


def cleanup_upload_root(root: str | Path | None) -> str | None:
    """Remove a TournaPro extraction root and report any cleanup failure.

    Deletion only proceeds when the candidate is not a symbolic link and
    resolves to a real directory whose name carries our prefix and whose parent
    is exactly the system temp directory. It never raises and never touches
    unrelated directories.
    """
    if not root:
        return None
    candidate = Path(root)
    try:
        if candidate.is_symlink():
            return f"Refused to remove '{candidate}': it is a symbolic link."
        path = candidate.resolve()
        temp_dir = Path(tempfile.gettempdir()).resolve()
    except OSError as exc:
        return f"Could not resolve the temporary upload path '{root}': {exc}"

    if not path.name.startswith(UPLOAD_ROOT_PREFIX):
        return f"Refused to remove '{path}': not a TournaPro upload directory."
    if path.parent != temp_dir:
        return f"Refused to remove '{path}': it is not inside the system temp directory."
    if not path.is_dir():
        return None

    try:
        shutil.rmtree(path)
    except OSError as exc:
        return f"Failed to remove the temporary upload directory '{path}': {exc}"
    return None


def safe_extract_zip(archive_bytes: bytes, target: str | Path) -> None:
    """Extract a ZIP into ``target`` while rejecting any path that escapes it."""
    target = Path(target).resolve()
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        members = archive.infolist()
        if len(members) > MAX_ARCHIVE_ENTRIES:
            raise UploadError(f"Archive contains too many entries ({len(members)}; limit {MAX_ARCHIVE_ENTRIES}).")
        extracted = 0
        for member in members:
            name = member.filename
            if not name or name.endswith(("/", "\\")):
                continue
            parts = Path(name).parts
            if parts and parts[0] == "__MACOSX":
                continue
            if ".." in parts or name.startswith(("/", "\\")):
                raise UploadError(f"Archive contains an unsafe path: '{name}'")
            dest = (target / name).resolve()
            if dest != target and target not in dest.parents:
                raise UploadError(f"Archive entry escapes the extract directory: '{name}'")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, open(dest, "wb") as out:
                while True:
                    chunk = src.read(1 << 20)
                    if not chunk:
                        break
                    extracted += len(chunk)
                    if extracted > MAX_UNCOMPRESSED_BYTES:
                        raise UploadError("Archive expands beyond the allowed uncompressed size limit.")
                    out.write(chunk)


def find_dataset_dir(root: str | Path, required: set[str]) -> Path | None:
    """Locate the dataset folder (archive root or a single enclosing directory)."""
    root = Path(root)
    if required <= {p.name for p in root.iterdir() if p.is_file()}:
        return root
    subdirs = [d for d in root.iterdir() if d.is_dir() and not d.name.startswith("__")]
    if len(subdirs) == 1 and required <= {p.name for p in subdirs[0].iterdir() if p.is_file()}:
        return subdirs[0]
    return None


def process_upload(session: Any, *, name: str | None, data: bytes | None) -> dict[str, Any]:
    """Extract, validate and activate an uploaded dataset archive.

    Returns a result dict whose ``status`` is one of ``empty``, ``unsupported``,
    ``archive_error``, ``incomplete``, ``invalid``, ``activation_error`` or
    ``ready``. The previously active dataset is replaced only after validation
    and context preparation both succeed; on any failure it is left untouched
    and only the failed upload's temporary directory is removed. The outcome is
    cached in the session keyed on the file's SHA-256 signature, so Streamlit
    reruns never re-extract and two different archives are never confused.
    """
    digest = hashlib.sha256(data).hexdigest() if data else None
    cached = _session_get(session, "upload_result")
    if cached and digest is not None and cached.get("signature") == digest:
        return cached

    result: dict[str, Any] = {"signature": digest, "status": "empty", "validation": None,
                              "error": None, "dataset_dir": None, "upload_root": None}
    if not name or not data:
        session["upload_result"] = result
        return result

    if not str(name).lower().endswith(".zip"):
        result["status"] = "unsupported"
        result["error"] = ("A single CSV cannot form a dataset. Upload a ZIP archive containing the "
                           "required files: the seven dataset CSVs plus config.json.")
        session["upload_result"] = result
        return result

    try:
        required = required_dataset_filenames()
    except Exception as exc:
        result["status"] = "backend_error"
        result["error"] = str(exc)
        session["upload_result"] = result
        return result

    root = Path(tempfile.mkdtemp(prefix=UPLOAD_ROOT_PREFIX))
    try:
        safe_extract_zip(data, root)
    except zipfile.BadZipFile:
        result["status"] = "archive_error"
        result["error"] = _join_messages("The uploaded file is not a valid ZIP archive.", cleanup_upload_root(root))
        session["upload_result"] = result
        return result
    except UploadError as exc:
        result["status"] = "archive_error"
        result["error"] = _join_messages(str(exc), cleanup_upload_root(root))
        session["upload_result"] = result
        return result
    except Exception as exc:
        result["status"] = "archive_error"
        result["error"] = _join_messages(f"Could not read the archive: {exc}", cleanup_upload_root(root))
        session["upload_result"] = result
        return result

    dataset_dir = find_dataset_dir(root, required)
    if dataset_dir is None:
        found = sorted({p.name for p in root.iterdir() if p.is_file()})
        detail = f" Found: {', '.join(found)}." if found else ""
        result["status"] = "incomplete"
        result["error"] = _join_messages(
            "The archive must contain every required file: " + ", ".join(sorted(required)) + "." + detail,
            cleanup_upload_root(root))
        session["upload_result"] = result
        return result

    try:
        context, validation = build_context_from_directory(dataset_dir)
    except Exception as exc:
        result["status"] = "invalid"
        result["error"] = _join_messages(str(exc), cleanup_upload_root(root))
        session["upload_result"] = result
        return result

    if context is None:
        result["status"] = "invalid"
        result["validation"] = validation
        result["error"] = cleanup_upload_root(root)
        session["upload_result"] = result
        return result

    previous_root = _session_get(session, "active_upload_root")
    try:
        activate_dataset(session, context, validation, source="uploaded", name=str(name),
                         dataset_dir=str(dataset_dir), upload_root=str(root))
    except Exception as exc:
        result["status"] = "activation_error"
        result["validation"] = validation
        result["error"] = _join_messages(f"Could not activate the uploaded dataset: {exc}",
                                         cleanup_upload_root(root))
        session["upload_result"] = result
        return result

    result.update(status="ready", validation=validation, dataset_dir=str(dataset_dir), upload_root=str(root))
    session["upload_result"] = result
    if previous_root and previous_root != str(root):
        cleanup_error = cleanup_upload_root(previous_root)
        if cleanup_error:
            session["upload_notice"] = cleanup_error
    return result
