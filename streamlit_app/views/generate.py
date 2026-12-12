import streamlit as st
from components.ui import page_header, nav_bar, key_values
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


def _number(value) -> str:
    if isinstance(value, (int, float)):
        return f"{value:,.2f}".rstrip("0").rstrip(".")
    return "—" if value is None else str(value)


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

        key_values([("Run ID", record.get("run_id")), ("Dataset", record.get("dataset_name")),
                    ("Algorithm", ALGO_NAMES.get(record.get("algorithm"), record.get("algorithm"))),
                    ("Duration", f"{record.get('duration', 0.0):.2f} s")])
        for name, res in (record.get("results") or {}).items():
            rows = [("Algorithm", ALGORITHM_LABELS.get(name, name)),
                    ("Feasible", "Yes" if res.get("feasible") else "No"),
                    ("Fitness", _number(res.get("fitness"))),
                    ("Soft penalty", _number(res.get("soft_penalty"))),
                    ("Execution time", f"{res.get('execution_time', 0.0):.2f} s")]
            metrics = res.get("metrics") or {}
            if metrics:
                rows.append(("Metrics", ", ".join(f"{k} = {_number(v)}" for k, v in metrics.items())))
            rows.append(("Schedule rows", len(res.get("best_schedule") or [])))
            key_values(rows)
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
