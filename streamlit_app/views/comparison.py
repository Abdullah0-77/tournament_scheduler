import pandas as pd
import streamlit as st

from backend_bridge import ALGORITHM_LABELS, HARD_CONSTRAINT_LABELS, UNAVAILABLE, format_metric, format_seconds
from components.ui import nav_bar, page_header, section_label
from state import current_results
from views.settings import ALGO_NAMES

# Direction hints shown next to each metric. "Lower/Higher is better" rows are
# ranked; "Informational" rows (run time, algorithm-specific counters) are shown
# but never ranked because they do not measure schedule quality.
_LOWER = "Lower is better"
_YES = "Yes is better"
_INFO = "Informational"

# Hard-constraint detail rows, kept in the backend's own order.
_HARD_KEYS = ("H1", "H2", "H3", "H4", "H5", "H6")

# Core rows always shown for every algorithm that produced a result.
_CORE_ROWS = (
    ("Feasible", "feasible", _YES, "feasible"),
    ("Fitness", "fitness", _LOWER, "number"),
    ("Soft penalty", "soft_penalty", _LOWER, "number"),
    ("Total hard-constraint violations", "h_total", _LOWER, "number"),
)


def _extract(result: dict) -> dict:
    """Pull the comparable values out of one stored algorithm result."""
    hard = result.get("hard_constraints")
    hard = hard if isinstance(hard, dict) else {}
    values = {
        "feasible": result.get("feasible"),
        "fitness": result.get("fitness"),
        "soft_penalty": result.get("soft_penalty"),
        "h_total": hard.get("H_total"),
        "execution_time": result.get("execution_time"),
        "metrics": result.get("metrics") or {},
    }
    for key in _HARD_KEYS:
        values[key] = hard.get(key)
    return values


def _raw_value(values: dict, key):
    if isinstance(key, tuple):  # ("metrics", "<metric name>")
        return values["metrics"].get(key[1])
    return values.get(key)


def _render_cell(kind: str, value) -> str:
    """Format a stored value; a missing value is shown as Unavailable, a 0 is kept."""
    if kind == "feasible":
        return UNAVAILABLE if value is None else ("Yes" if value else "No")
    return format_metric(value)


def _best_columns(kind: str, direction: str, raw: list) -> list[int]:
    """Column positions holding the better value, or ``[]`` when not rankable.

    A row is only ranked when it has a comparison direction and at least two
    algorithms actually report a value, so missing or informational values are
    never ranked.
    """
    present = [(i, value) for i, value in enumerate(raw) if value is not None]
    if len(present) < 2:
        return []
    if kind == "feasible":
        yes = [i for i, value in present if value]
        return yes if yes else []
    if direction == _LOWER:
        target = min(value for _, value in present)
    else:
        return []
    return [i for i, value in present if value == target]


def _specs(values_per_algorithm: list[dict]) -> list[tuple]:
    """Row specs: core rows, the hard rows actually reported, run time, then metrics."""
    specs = list(_CORE_ROWS)
    for key in _HARD_KEYS:
        if any(values.get(key) is not None for values in values_per_algorithm):
            specs.append((HARD_CONSTRAINT_LABELS.get(key, key), key, _LOWER, "number"))
    specs.append(("Execution time (s)", "execution_time", _INFO, "number"))
    metric_keys: list[str] = []
    for values in values_per_algorithm:
        for key in values["metrics"]:
            if key not in metric_keys:
                metric_keys.append(key)
    for key in metric_keys:
        specs.append((key, ("metrics", key), _INFO, "number"))
    return specs


def build_comparison(record: dict) -> tuple[pd.DataFrame, set[tuple[int, str]], list[str]]:
    """Build the comparison table for one attempt.

    Returns the table, the set of "better value" cells to highlight, and the
    backend names of the algorithms that produced a result. Only algorithms in
    ``record["results"]`` become columns, so a failed algorithm is never presented
    as a successful result.
    """
    names = [name for name in (record.get("order") or []) if name in (record.get("results") or {})]
    labels = [ALGORITHM_LABELS.get(name, name) for name in names]
    values_per_algorithm = [_extract(record["results"][name]) for name in names]

    rows: list[list] = []
    best: set[tuple[int, str]] = set()
    for row_index, (label, key, direction, kind) in enumerate(_specs(values_per_algorithm)):
        raw = [_raw_value(values, key) for values in values_per_algorithm]
        rows.append([label, *[_render_cell(kind, value) for value in raw], direction])
        for column_index in _best_columns(kind, direction, raw):
            best.add((row_index, labels[column_index]))

    frame = pd.DataFrame(rows, columns=["Metric", *labels, "Better when"])
    return frame, best, names


def _no_results() -> None:
    last = st.session_state.last_run
    if last and last.get("dataset_key") == st.session_state.dataset_key \
            and last.get("status") in ("failed", "no_dataset", "unsupported_algorithm", "invalid_config"):
        st.error("The last scheduling attempt did not produce a usable schedule, so there is nothing to compare.")
        detail = last.get("error") or "; ".join((last.get("failures") or {}).values())
        if detail:
            st.caption(detail)
        return
    st.info("No scheduling result is available yet. Run the generate step and compare the algorithms afterwards.")


def _fitness_chart(record: dict, names: list[str]) -> None:
    """Bar chart of fitness across the attempt, shown only when it is fully available."""
    if len(names) < 2:
        return
    values = {ALGORITHM_LABELS.get(name, name): record["results"][name].get("fitness") for name in names}
    if any(value is None for value in values.values()):
        st.caption("Fitness chart hidden: at least one algorithm has no fitness value, so the bars would be incomplete.")
        return
    section_label("Fitness by algorithm (lower is better)")
    st.bar_chart(pd.Series({label: float(value) for label, value in values.items()}),
                 color="#1f5fa8", height=280)


def render() -> None:
    page_header("Compare algorithms", "Side-by-side metrics for every algorithm that produced a schedule in the same run.")

    record = current_results()
    if record is None:
        _no_results()
        nav_bar(back=("Back to results", "cmp_back", "results"))
        return

    st.caption(f"Run {record.get('run_id') or UNAVAILABLE} · {record.get('dataset_name') or UNAVAILABLE} · "
               f"{ALGO_NAMES.get(record.get('algorithm'), record.get('algorithm') or UNAVAILABLE)} · "
               f"{format_seconds(record.get('duration'))}")

    frame, best, names = build_comparison(record)
    if not names:
        st.error("This attempt produced no successful schedule, so there is nothing to compare.")
        nav_bar(back=("Back to results", "cmp_back", "results"))
        return

    if len(names) == 1:
        st.info("Only one algorithm produced a result in this run, so no cross-algorithm comparison is available.")

    styled = frame.style.apply(
        lambda col: ["font-weight: 700; background-color: #e8f0fa" if (i, col.name) in best else ""
                     for i in range(len(col))])
    st.dataframe(styled, hide_index=True, width="stretch")
    st.caption("Highlight marks the better value in that row only, among the algorithms that produced a result. "
               "Informational rows (run time, algorithm-specific counters) are not ranked, and a metric is compared "
               "only when at least two algorithms report it — no algorithm is declared best overall from one metric.")

    _fitness_chart(record, names)

    for name, reason in (record.get("failures") or {}).items():
        st.warning(f"{ALGORITHM_LABELS.get(name, name)} did not produce a schedule: {reason}")

    section_label("Schedule to use")
    if st.session_state.get("compare_selected") not in names:
        st.session_state.compare_selected = names[0]
    st.radio("Schedule to use", names, key="compare_selected", horizontal=True, label_visibility="collapsed",
             format_func=lambda name: ALGORITHM_LABELS.get(name, name))
    nav_bar(back=("Back to results", "cmp_back", "results"),
            forward=(f"Use {ALGORITHM_LABELS.get(st.session_state.compare_selected, st.session_state.compare_selected)} schedule",
                     "cmp_use_bottom", "final"))
