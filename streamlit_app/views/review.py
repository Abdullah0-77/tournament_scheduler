import streamlit as st
from components.ui import tag, page_header, esc, nav_bar, key_values
from state import go
import backend_bridge
import logic


def _check_row(title: str, detail: str, valid: bool, target: int) -> None:
    with st.container(key=f"row_check_{target}"):
        c = st.columns([5, 1.3, 0.9], vertical_alignment="center")
        c[0].markdown(f'<div class="row-title">{esc(title)}</div><div class="row-sub">{esc(detail)}</div>', unsafe_allow_html=True)
        c[1].markdown(tag("OK", "ok") if valid else tag("Needs review", "warn"), unsafe_allow_html=True)
        c[2].button("Edit", key=f"link_edit_{target}", type="tertiary", on_click=go, args=("create",),
                    kwargs={"setup_step": target})


def _active_dataset_section() -> None:
    """Describe the dataset the backend is actually using, from live session state.

    Values come from :func:`backend_bridge.active_dataset_summary`; nothing is
    hardcoded and missing values are reported as unavailable rather than invented.
    """
    summary = backend_bridge.active_dataset_summary(st.session_state)
    with st.container(border=True, key="panel_dataset"):
        st.subheader("Active dataset")
        if summary is None:
            st.caption("No active dataset yet. Complete the setup wizard or upload a dataset archive.")
            return
        unavailable = backend_bridge.UNAVAILABLE
        rows = [
            ("Source", summary["source"]),
            ("Name", summary["name"]),
            ("Dataset key", summary["key"]),
            ("Teams", summary["num_teams"]),
            ("Matches", summary["num_matches"]),
            ("Venues", summary["num_venues"]),
            ("Dates", summary["num_dates"]),
            ("Time slots", summary["num_slots"]),
        ]
        key_values([(label, value if value is not None else unavailable) for label, value in rows])
        if not summary["valid"]:
            st.caption("The backend validation result for this dataset is unavailable.")
        elif summary["has_reference_schedule"]:
            st.caption("A feasible_schedule.csv reference is present and will seed the optimizer.")


def render() -> None:
    s = st.session_state
    n_teams, courts, days, slots, matches = len(s.teams), logic.venue_courts(), logic.n_days(), logic.total_slots(), logic.expected_matches()
    cap = min(100, round(100 * matches / slots)) if slots else 0
    page_header("Review and validation", "Check the tournament setup before choosing an algorithm.")

    problems = []
    if n_teams < 2:
        problems.append("Add at least two teams.")
    if slots < matches:
        problems.append(f"Capacity ({slots} slots) is below the {matches} matches required.")

    main, side = st.columns([2.2, 1], gap="large")
    with main:
        if problems:
            st.error("Resolve these issues before continuing:\n\n" + "\n".join(f"- {p}" for p in problems))
        else:
            st.success("All required checks passed.")
        if slots and cap > 85 and not problems:
            st.info(f"Capacity is tight: {matches} matches in {slots} slots ({cap}%). The scheduler may have little room to balance rest times.")
        with st.container(border=True, key="panel_checklist"):
            _check_row("Teams and format", f"{n_teams} teams · {s.t_format} · {matches} matches expected", n_teams >= 2, 1)
            _check_row("Venues and capacity", f"{sum(v['available'] for v in s.venues)} venues · {courts} courts · {slots} slots", slots >= matches, 2)
            _check_row("Dates", f"{logic.fmt_date_range()} · {days} day(s)", s.d_end >= s.d_start, 3)
            _check_row("Scheduling constraints", f"{int(s.pref_rest_on) + int(s.pref_max_on)} hard rules · "
                       f"{int(s.pref_early_on) + int(s.pref_venue_on)} priorities enabled", True, 5)
        _active_dataset_section()
    with side:
        with st.container(border=True, key="panel_summary"):
            st.subheader(s.t_name or "Untitled tournament")
            key_values([("Sport", s.t_sport), ("Format", s.t_format), ("Teams", n_teams), ("Courts", courts),
                        ("Days", days), ("Match slots", slots), ("Matches needed", matches)])
            st.progress(cap / 100 if slots else 0.0, text=f"Slot usage: {cap}%")

    nav_bar(back=("Back to setup", "review_back", "create"),
            forward=("Choose algorithm", "review_next", "algorithm"), forward_disabled=bool(problems))
