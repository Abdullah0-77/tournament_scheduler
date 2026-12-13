import streamlit as st

from backend_bridge import ALGORITHM_LABELS, UNAVAILABLE, current_schedule_rows
from components.schedule import constraint_table, schedule_df, team_slots
from components.ui import nav_bar, page_header, section_label
from state import current_results

VIEWS = {"table": "Table", "calendar": "Calendar", "team": "By team"}


def _calendar(df) -> None:
    for date, day in df.groupby("Date", sort=False):
        section_label(date)
        day = day.assign(Court_=day["Venue"] + " · " + day["Court"], Fixture=day["Team A"] + " vs " + day["Team B"])
        grid = day.pivot_table(index="Time", columns="Court_", values="Fixture", aggfunc=" / ".join, fill_value="")
        grid.columns.name = None
        st.dataframe(grid, width="stretch")


def _by_team(df, query: str) -> None:
    slots = team_slots(df)
    teams = sorted(slots["Team"].unique())
    shown = [t for t in teams if query in t.lower()]
    if not shown:
        st.info("No teams match your search.")
    for t in shown:
        mine = df[(df["Team A"] == t) | (df["Team B"] == t)].copy()
        mine["Opponent"] = mine.apply(lambda r: r["Team B"] if r["Team A"] == t else r["Team A"], axis=1)
        with st.expander(f"{t} · {len(mine)} matches"):
            st.dataframe(mine[["Match", "Date", "Time", "Opponent", "Venue", "Court"]], hide_index=True, width="stretch")


def _evaluable(rows) -> bool:
    """True when every row has a real HH:MM start time, so per-team maths can run.

    ``team_slots``/``constraint_table`` split the Time column into hours and
    minutes, so a row whose time is unresolved (``Unavailable``) must never reach
    them.
    """
    for row in rows:
        text = row.get("Time")
        hour, _, minute = text.partition(":") if isinstance(text, str) else ("", "", "")
        if not (hour.isdigit() and minute.isdigit()):
            return False
    return True


def _selected_order(record) -> list[str]:
    """The successful algorithms of the attempt, in the order they were run."""
    results = record.get("results") or {}
    order = [name for name in (record.get("order") or []) if name in results]
    return order or list(results)


def _resolve_selected(requested, order: list[str]) -> str:
    """Pick the algorithm to display.

    ``compare_selected`` is trusted only when it is one of this attempt's
    successful results. Its default value ``"MA"`` is a UI label (not a backend
    name) and a selection from an earlier run may have failed in this one, so
    anything not present in *order* falls back to the first successful algorithm.
    """
    return requested if requested in order else order[0]


def _nav() -> None:
    nav_bar(back=("Back to comparison", "final_back", "comparison"),
            forward=("Adjust and regenerate", "final_regen", "settings"), forward_variant="secondary")


def _no_results() -> None:
    last = st.session_state.last_run
    if last and last.get("dataset_key") == st.session_state.dataset_key \
            and last.get("status") in ("failed", "no_dataset", "unsupported_algorithm", "invalid_config"):
        st.error("The last scheduling attempt did not produce a usable schedule, so there is no final schedule to show.")
        detail = last.get("error") or "; ".join((last.get("failures") or {}).values())
        if detail:
            st.caption(detail)
        return
    st.info("No scheduling result is available yet. Generate a schedule, then choose the one to use on the "
            "comparison page.")


def render() -> None:
    s = st.session_state
    title = f"Final schedule: {s.t_name}"

    record = current_results()
    if record is None:
        page_header(title)
        _no_results()
        _nav()
        return

    order = _selected_order(record)
    if not order:
        page_header(title)
        st.error("The last run produced no successful schedule, so there is nothing to display.")
        for name, reason in (record.get("failures") or {}).items():
            st.caption(f"{ALGORITHM_LABELS.get(name, name)} did not return a schedule: {reason}")
        _nav()
        return

    requested = s.get("compare_selected")
    selected = _resolve_selected(requested, order)
    s.compare_selected = selected

    rows = current_schedule_rows(s, selected) or []
    df = schedule_df(rows)
    evaluable = bool(rows) and _evaluable(rows)

    if df.empty:
        subtitle = "No matches in this schedule"
    elif evaluable:
        dates = list(dict.fromkeys(df["Date"]))
        subtitle = f"{len(df)} matches · {team_slots(df)['Team'].nunique()} teams · {dates[0]} to {dates[-1]}"
    else:
        subtitle = f"{len(df)} matches"

    head, acts = st.columns([2.2, 1.4], vertical_alignment="bottom")
    with head:
        page_header(title, subtitle)
    with acts:
        st.download_button("Export CSV", df.to_csv(index=False), "tournament-schedule.csv", "text/csv",
                           icon=":material/download:", width="stretch", key="export_csv", disabled=df.empty)
    st.caption(f"Showing the {ALGORITHM_LABELS.get(selected, selected)} schedule from run "
               f"{record.get('run_id') or UNAVAILABLE} · dataset {record.get('dataset_name') or UNAVAILABLE}.")

    if requested not in order and requested in (record.get("failures") or {}):
        st.warning(f"{ALGORITHM_LABELS.get(requested, requested)} did not produce a schedule in this run: "
                   f"{record['failures'][requested]}. Showing {ALGORITHM_LABELS.get(selected, selected)} instead.")

    if len(order) > 1:
        section_label("Schedule to use")
        st.radio("Schedule to use", order, key="compare_selected", horizontal=True, label_visibility="collapsed",
                 format_func=lambda name: ALGORITHM_LABELS.get(name, name))

    if df.empty:
        st.info("The selected algorithm returned an empty schedule, so there is nothing to display or export.")
        _nav()
        return

    a, b = st.columns([1.4, 1], vertical_alignment="center")
    a.radio("View", list(VIEWS), key="view", format_func=VIEWS.get, horizontal=True, label_visibility="collapsed")
    b.text_input("Search team or venue", key="query", placeholder="Search team or venue", label_visibility="collapsed")

    q = s.query.strip().lower()
    filtered = df[df.apply(lambda r: q in " ".join(r.astype(str)).lower(), axis=1)] if q else df
    if s.view == "table":
        if filtered.empty:
            st.info("No matches match your search.")
        else:
            st.dataframe(filtered, hide_index=True, width="stretch")
    elif s.view == "calendar":
        if filtered.empty:
            st.info("No matches match your search.")
        else:
            _calendar(filtered)
    elif not evaluable:
        st.info("The by-team view needs resolved match times, which are unavailable for this schedule.")
    else:
        _by_team(df, q)

    if not evaluable:
        st.caption("Some rows carry unresolved team, slot or venue values, so per-team checks are skipped.")
    else:
        failed = int(constraint_table(df)["Status"].eq("Fail").sum())
        if failed:
            st.error(f"{failed} hard constraint(s) violated in this schedule. See Results for details.")
        else:
            st.success("No hard-constraint violations found in this schedule (checked from the rows above).")
        st.caption("Computed from the displayed rows and the current session preferences; these UI checks are "
                   "not the authoritative backend hard-constraint metrics.")

    _nav()
