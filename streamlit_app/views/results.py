import re

import streamlit as st

from backend_bridge import (
    ALGORITHM_LABELS,
    HARD_CONSTRAINT_LABELS,
    HARD_STATUS_LABELS,
    SOFT_COMPONENT_LABELS,
    UNAVAILABLE,
    current_schedule_rows,
    format_metric,
    format_seconds,
)
from components.schedule import constraint_table, evaluate, schedule_df
from components.ui import key_values, nav_bar, page_header, section_label
from state import current_results
from views.settings import ALGO_NAMES

SHOWN = ["Match", "Time", "Team A", "Team B", "Venue", "Court"]


def _last_attempt():
    """The most recent attempt, but only when it belongs to the active dataset."""
    s = st.session_state
    last = s.last_run
    if last and last.get("dataset_key") == s.dataset_key:
        return last
    return None


def _yes_no(value) -> str:
    return UNAVAILABLE if value is None else ("Yes" if value else "No")


def _evaluable(rows) -> bool:
    """True when every row has a real HH:MM start time, so per-team checks can run."""
    for row in rows:
        text = row.get("Time")
        hour, _, minute = text.partition(":") if isinstance(text, str) else ("", "", "")
        if not (hour.isdigit() and minute.isdigit()):
            return False
    return True


_HARD_CODE_RE = re.compile(r"\bH([1-6])\b")


def _describe_hard_errors(errors) -> str:
    """Rewrite the backend's ``H1 has 2 violation(s)`` messages with descriptive labels."""
    def _replace(match):
        return HARD_CONSTRAINT_LABELS.get(f"H{match.group(1)}", match.group(0))
    return "; ".join(_HARD_CODE_RE.sub(_replace, str(error)) for error in errors)


def _hard_constraint_rows(hard) -> list[tuple[str, str]]:
    if not isinstance(hard, dict) or not hard:
        return []
    status = hard.get("status")
    rows = [("Status", HARD_STATUS_LABELS.get(status, str(status or UNAVAILABLE))),
            ("Total hard-constraint violations", format_metric(hard.get("H_total")))]
    for code, label in HARD_CONSTRAINT_LABELS.items():
        if code in hard:
            rows.append((label, format_metric(hard[code])))
    if "H6_shortfall_hours" in hard:
        rows.append(("Rest shortfall (h)", format_metric(hard.get("H6_shortfall_hours"))))
    return rows


def _no_results() -> None:
    last = _last_attempt()
    if last is not None and last.get("status") in (
            "failed", "no_dataset", "unsupported_algorithm", "invalid_config"):
        st.error("The last scheduling attempt did not produce a usable schedule.")
        detail = last.get("error") or "; ".join((last.get("failures") or {}).values())
        if detail:
            st.caption(detail)
        return
    st.info("No scheduling result is available yet. Choose an algorithm and press "
            "“Generate schedule” to run the engine on the active dataset.")


def _run_summary(record) -> None:
    with st.container(border=True, key="panel_run"):
        st.subheader("Run information")
        key_values([
            ("Algorithm", ALGO_NAMES.get(record.get("algorithm"), record.get("algorithm") or UNAVAILABLE)),
            ("Dataset", record.get("dataset_name") or UNAVAILABLE),
            ("Duration", format_seconds(record.get("duration"))),
        ])
        if record.get("status") == "partial":
            st.warning("The run produced a result, but not every selected algorithm returned a schedule.")
    for name, reason in (record.get("failures") or {}).items():
        st.caption(f"{ALGORITHM_LABELS.get(name, name)} did not return a schedule: {reason}")


def _schedule_block(name: str, result) -> None:
    rows = current_schedule_rows(st.session_state, name)
    if not rows:
        st.warning("This algorithm returned an empty schedule.")
        return

    df = schedule_df(rows)
    if not _evaluable(rows):
        st.caption("Some rows carry unresolved team, slot or venue values, so per-team checks are skipped.")
        st.dataframe(df[SHOWN], hide_index=True, width="stretch")
        return

    m = evaluate(df)
    table = constraint_table(df)
    cols = st.columns(4)
    cols[0].metric("Matches scheduled", m["matches"])
    cols[1].metric("Teams", m["teams"])
    cols[2].metric("Team conflicts", m["team_conflicts"])
    cols[3].metric("Court conflicts", m["venue_conflicts"])
    failed = int((table["Status"] == "Fail").sum())
    if failed:
        st.error(f"{failed} hard constraint{'s' if failed != 1 else ''} violated. See the table below.")
    else:
        st.success("No hard constraints are violated in this schedule.")

    section_label("Constraint checks")
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("Computed from the schedule rows and the rules set during setup. Rules switched off in setup are shown as not enforced. These UI checks use the current session preferences and are not the authoritative backend hard-constraint metrics.")

    left, right = st.columns([1.3, 1], gap="large")
    with left:
        section_label("Matches per team")
        st.bar_chart(m["per_team"].rename("Matches"), horizontal=True, color="#1f5fa8", height=300)
    with right:
        section_label(f"First day: {df['Date'].iloc[0]}")
        st.dataframe(df[df["Date"] == df["Date"].iloc[0]][SHOWN], hide_index=True, width="stretch")


def _algorithm_block(name: str, result) -> None:
    with st.container(border=True, key=f"result_{name}"):
        st.subheader(ALGORITHM_LABELS.get(name, name))
        key_values([
            ("Feasible", _yes_no(result.get("feasible"))),
            ("Fitness", format_metric(result.get("fitness"))),
            ("Soft penalty", format_metric(result.get("soft_penalty"))),
            ("Execution time", format_seconds(result.get("execution_time"))),
            ("Schedule rows", len(result.get("best_schedule") or [])),
        ])

        components = result.get("soft_components")
        if isinstance(components, dict) and components:
            section_label("Soft components")
            key_values([(SOFT_COMPONENT_LABELS.get(key, key), format_metric(value))
                        for key, value in components.items()])
            st.caption("Schedule-quality goals (lower is better). Rest fairness: how evenly rest is spread across "
                       "teams. Slot balance: how evenly each team's matches use the available time slots. "
                       "Preference satisfaction: how well teams' slot and venue preferences are met.")
        elif components is None:
            st.caption(f"Soft components: {UNAVAILABLE}.")

        metrics = result.get("metrics") or {}
        if metrics:
            section_label("Algorithm metrics")
            key_values([(key, format_metric(value)) for key, value in metrics.items()])
        else:
            st.caption("Algorithm metrics: not available for this algorithm.")

        section_label("Hard constraints")
        hard = result.get("hard_constraints")
        hard_rows = _hard_constraint_rows(hard)
        if hard_rows:
            key_values(hard_rows)
            st.caption("Backend hard constraints, shown as the number of violations of each rule (0 = satisfied).")
            errors = hard.get("errors") if isinstance(hard, dict) else None
            if errors:
                st.caption(_describe_hard_errors(errors))
        else:
            st.caption(UNAVAILABLE)

        _schedule_block(name, result)


def render() -> None:
    page_header("Results", "Constraint checks and balance for the generated schedule.")

    record = current_results()
    if record is None:
        _no_results()
    else:
        _run_summary(record)
        results = record.get("results") or {}
        order = [name for name in (record.get("order") or []) if name in results] or list(results)
        for name in order:
            _algorithm_block(name, results[name])

    nav_bar(back=("Adjust settings", "res_rerun", "settings"),
            forward=("Compare algorithms", "res_cmp", "comparison"))
