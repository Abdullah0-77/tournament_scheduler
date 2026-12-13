import pandas as pd
import streamlit as st
from components.ui import page_header, nav_bar, key_values, section_label
from state import consume_generation_request, execute_selection
from views.settings import ALGO_NAMES
from backend_bridge import ALGORITHM_LABELS

# Execution contract: the schedule is generated only when the user explicitly
# requests it (the "Generate schedule" button sets ``gen_requested``). The
# request is consumed exactly once here, so a Streamlit rerun can never trigger
# a second run, and nothing runs while the page merely loads.

_STATUS_TEXT = {
    "succeeded": ("The scheduling run finished successfully.", "success"),
    "partial": ("The run produced a result, but not every selected algorithm returned a schedule.", "warning"),
    "no_dataset": ("No active dataset is prepared, so no schedule can be generated.", "error"),
    "unsupported_algorithm": ("The selected algorithm is not supported by the scheduling engine.", "error"),
    "invalid_config": ("The current settings are not valid, so the schedule was not generated.", "error"),
    "failed": ("The scheduling run did not produce a usable schedule.", "error"),
}

_METRIC_LABELS = {
    "generations_run": "Generations Run",
    "total_evaluations": "Total Evaluations",
    "ls_evaluations": "Local Search Evaluations",
    "ls_improvements": "Local Search Improvements",
    "ls_calls": "Local Search Calls",
    "max_matches_per_team_per_day_limit": "Daily Match Limit",
    "max_matches_per_team_per_day_observed": "Maximum Matches per Team per Day",
    "max_matches_per_team_per_day_violations": "Teams Exceeding Daily Match Limit",
}

_LS_HISTORY_COLUMNS = [
    ("Generation", "generation"),
    ("LS Calls", "ls_calls"),
    ("LS Evaluations", "ls_evaluations"),
    ("LS Improvements", "ls_improvements"),
]


def _number(value) -> str:
    if isinstance(value, (int, float)):
        return f"{value:,.2f}".rstrip("0").rstrip(".")
    return "—" if value is None else str(value)


def _ls_history_frame(history: list[dict]) -> pd.DataFrame:
    columns = [label for label, _ in _LS_HISTORY_COLUMNS]
    rows = [
        {label: entry.get(key) for label, key in _LS_HISTORY_COLUMNS}
        for entry in history
    ]
    frame = pd.DataFrame(rows, columns=columns)
    if not frame.empty:
        frame = frame.sort_values("Generation", kind="stable", ignore_index=True)
    return frame


def _render_algorithm_metrics(metrics: dict) -> None:
    summary = [
        (_METRIC_LABELS.get(key, key.replace("_", " ").title()), _number(value))
        for key, value in metrics.items()
        if key != "ls_history" and not isinstance(value, (dict, list, tuple))
    ]
    history = metrics.get("ls_history")
    if not summary and not history:
        return

    section_label("Algorithm metrics")
    if summary:
        key_values(summary)
    if history:
        section_label("Local Search History")
        st.dataframe(_ls_history_frame(history), hide_index=True, width="stretch")


def _last_visible_record():
    """The most recent attempt, but only when it belongs to the active dataset."""
    s = st.session_state
    last = s.last_run
    if last and last.get("dataset_key") == s.dataset_key:
        return last
    return None


def _report(record) -> None:
    with st.container(border=True, key="panel_outcome"):
        st.subheader("Run status")
        if record is None:
            st.info("Ready. Press “Generate schedule” to run the selected algorithm.")
            return

        status = record.get("status")
        message, _ = _STATUS_TEXT.get(status, (f"Run status: {status}", "info"))
        if status == "succeeded":
            st.success(message)
        elif status == "partial":
            st.warning(message)
        else:
            st.error(message)
            detail = record.get("error") or "; ".join((record.get("failures") or {}).values())
            if detail:
                st.caption(detail)
            return

        key_values([("Dataset", record.get("dataset_name")),
                    ("Algorithm", ALGO_NAMES.get(record.get("algorithm"), record.get("algorithm"))),
                    ("Duration", f"{record.get('duration', 0.0):.2f} s")])
        for name, res in (record.get("results") or {}).items():
            rows = [("Algorithm", ALGORITHM_LABELS.get(name, name)),
                    ("Feasible", "Yes" if res.get("feasible") else "No"),
                    ("Fitness", _number(res.get("fitness"))),
                    ("Soft penalty", _number(res.get("soft_penalty"))),
                    ("Execution time", f"{res.get('execution_time', 0.0):.2f} s")]
            metrics = res.get("metrics") or {}
            rows.append(("Schedule rows", len(res.get("best_schedule") or [])))
            key_values(rows)
            _render_algorithm_metrics(metrics)
        for name, reason in (record.get("failures") or {}).items():
            st.caption(f"{ALGORITHM_LABELS.get(name, name)} did not run: {reason}")


def render() -> None:
    s = st.session_state
    page_header("Generate schedule", "Review the run configuration, then run the scheduling engine.")

    record = None
    if consume_generation_request():
        record = execute_selection()

    with st.container(border=True, key="panel_generate"):
        st.subheader("Run configuration")
        key_values([("Tournament", s.t_name), ("Teams", len(s.teams)), ("Format", s.t_format),
                    ("Algorithm", ALGO_NAMES.get(s.algorithm, s.algorithm))])

    _report(record if record is not None else _last_visible_record())
    nav_bar(back=("Back to settings", "generate_back", "settings"),
            forward=("View results", "explore", "results"))
