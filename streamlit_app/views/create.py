import datetime as dt
import streamlit as st
from components.setup import setup_shell
from components.ui import md, tag, esc, btn, section_label
from data import CREATE_STEPS, CREATE_HEADINGS
import backend_bridge
import logic

SPORTS = ["Basketball", "Football", "Volleyball", "Hockey"]
FORMATS = ["Round robin", "Double round robin", "Group stage", "Knockout"]
SUPPORTED_FORMAT = backend_bridge.SUPPORTED_CREATE_FORMAT
TZ = ["UTC−05:00 Eastern Time", "UTC−06:00 Central Time", "UTC−08:00 Pacific Time"]
LEVELS = ["High", "Medium", "Low"]
# Fixed sample columns: not yet derived from the dates / slots configured in the "Dates and time slots" step.
SLOT_LABELS = ["Sat 9", "Sat 11", "Sat 13", "Sat 15", "Sun 9", "Sun 11", "Sun 13", "Sun 15"]
AV_SYMBOL = {0: "✓", 1: "★", 2: "×"}


# ---- callbacks --------------------------------------------------------------
def _add_team() -> None:
    name = st.session_state.new_team.strip()
    if not name:
        return
    if name.lower() in (t.lower() for t in st.session_state.teams):
        st.toast(f"“{name}” is already in the roster.", icon=":material/warning:")
        return
    st.session_state.teams = [*st.session_state.teams, name]
    st.session_state.new_team = ""


def _remove_team(i: int) -> None:
    st.session_state.teams = [t for x, t in enumerate(st.session_state.teams) if x != i]


def _cycle(r: int, c: int, current: int) -> None:
    st.session_state.avail[f"{r},{c}"] = (current + 1) % 3


def _av_default(r: int, c: int) -> int:
    return 2 if (r + c) % 11 == 0 else 1 if (r + c) % 7 == 0 else 0


# ---- venue dialog -----------------------------------------------------------
def _t(s: str) -> dt.time:
    return dt.time.fromisoformat(s)


@st.dialog("Venue")
def venue_dialog(idx: int | None) -> None:
    venues = st.session_state.venues
    v = venues[idx] if idx is not None else {"name": "", "courts": 2, "hours": "09:00–18:00", "available": True}
    o, c = v["hours"].split("–")
    name = st.text_input("Venue name", v["name"])
    courts = st.number_input("Courts", 1, 20, int(v["courts"]))
    c1, c2 = st.columns(2)
    open_t = c1.time_input("Opens", _t(o))
    close_t = c2.time_input("Closes", _t(c))
    avail = st.toggle("Available for scheduling", v["available"])
    err = None
    if not name.strip():
        err = "Venue name is required."
    elif close_t <= open_t:
        err = "Closing time must be after opening time."
    if err:
        st.error(err)
    a, b, d = st.columns(3)
    if a.button("Save", type="primary", disabled=bool(err), width="stretch"):
        rec = {"name": name.strip(), "courts": int(courts), "hours": f"{open_t:%H:%M}–{close_t:%H:%M}", "available": avail}
        if idx is None:
            venues.append(rec)
        else:
            venues[idx] = rec
        st.rerun()
    if idx is not None and len(venues) > 1 and d.button("Delete", width="stretch"):
        venues.pop(idx)
        st.rerun()


# ---- step bodies ------------------------------------------------------------
def _details() -> None:
    with st.container(border=True, key="panel_details"):
        a, b = st.columns(2, gap="medium")
        a.text_input("Tournament name", key="t_name", placeholder="e.g. Summer Championship 2025")
        b.selectbox("Sport", SPORTS, key="t_sport")
        a, b = st.columns(2, gap="medium")
        a.selectbox("Competition format", FORMATS, key="t_format")
        b.selectbox("Timezone", TZ, key="t_tz")
        a, b = st.columns(2, gap="medium")
        a.number_input("Match duration (min)", 5, 240, key="t_duration", step=5)
        b.number_input("Buffer between matches (min)", 0, 120, key="t_buffer", step=5,
                       help="Changeover time reserved after every match on the same court.")
        st.text_area("Notes (optional)", key="t_notes", height=90)


def _teams() -> None:
    teams = st.session_state.teams
    with st.container(border=True, key="panel_roster"):
        i, b = st.columns([4, 1], vertical_alignment="bottom")
        i.text_input("Add a team", key="new_team", placeholder="Team name", on_change=_add_team)
        with b:
            btn("Add team", "add_team", "primary", "plus", on_click=_add_team, full=True)
        md(f'<div class="muted">{len(teams)} team{"s" if len(teams) != 1 else ""} in the roster</div>')
        for idx, team in enumerate(teams):
            with st.container(key=f"row_team_{idx}"):
                c = st.columns([0.6, 6, 1.4], vertical_alignment="center")
                c[0].markdown(f'<span class="muted">{idx + 1}</span>', unsafe_allow_html=True)
                c[1].markdown(f'<span class="row-title">{esc(team)}</span>', unsafe_allow_html=True)
                c[2].button("Remove", key=f"rm_team_{idx}_{team}", type="tertiary", icon=":material/close:",
                            on_click=_remove_team, args=(idx,), help=f"Remove {team}")
        if not teams:
            st.info("No teams yet. Add at least two to continue.")


def _venues() -> None:
    venues = st.session_state.venues
    with st.container(border=True, key="panel_venues"):
        h = st.columns([3, 1, 2, 1.6, 1])
        for col, label in zip(h, ["Venue", "Courts", "Hours", "Status", ""]):
            col.markdown(f'<div class="row-head">{label}</div>', unsafe_allow_html=True)
        for i, v in enumerate(venues):
            with st.container(key=f"row_venue_{i}"):
                c = st.columns([3, 1, 2, 1.6, 1], vertical_alignment="center")
                c[0].markdown(f'<span class="row-title">{esc(v["name"])}</span>', unsafe_allow_html=True)
                c[1].markdown(str(v["courts"]))
                c[2].markdown(v["hours"])
                c[3].markdown(tag("Available", "ok") if v["available"] else tag("Unavailable", "err"), unsafe_allow_html=True)
                with c[4]:
                    if btn("Edit", f"edit_venue_{i}", "link"):
                        venue_dialog(i)
        if btn("Add venue", "add_venue", "secondary", "plus"):
            venue_dialog(None)
    if not any(v["available"] for v in venues):
        st.warning("No venue is marked available, so no matches can be scheduled.")


def _dates() -> None:
    with st.container(border=True, key="panel_dates"):
        a, b = st.columns(2, gap="medium")
        a.date_input("Start date", key="d_start")
        b.date_input("End date", key="d_end")
        a, b = st.columns(2, gap="medium")
        a.time_input("Daily start", key="d_open", step=900)
        b.time_input("Daily end", key="d_close", step=900)
    spd, days, total, need = logic.slots_per_day(), logic.n_days(), logic.total_slots(), logic.expected_matches()
    section_label("Capacity")
    m = st.columns(4)
    m[0].metric("Days", days)
    m[1].metric("Courts available", logic.venue_courts())
    m[2].metric("Match slots", total, help=f"{spd} per day, based on match duration plus buffer.")
    m[3].metric("Matches needed", need, help="Expected number of matches for the selected format and team count.")
    if total >= need and total > 0:
        st.success(f"Capacity is sufficient: {total} slots for {need} matches.")
    else:
        st.error(f"Capacity is too low: {total} slots for {need} matches. Add days, courts or longer daily hours.")


def _availability() -> None:
    teams = st.session_state.teams[:6]
    supported = backend_bridge.AVAILABILITY_MAPPING_SUPPORTED
    with st.container(border=True, key="panel_avail"):
        if supported:
            st.caption("Click a cell to cycle: available (✓) → preferred (★) → unavailable (×).")
        else:
            st.warning(backend_bridge.AVAILABILITY_UNSUPPORTED_NOTE)
        with st.container(key="avail_grid"):
            head = st.columns([2.4] + [1] * 8)
            head[0].markdown('<div class="avail-head" style="text-align:left">Team</div>', unsafe_allow_html=True)
            for i, lab in enumerate(SLOT_LABELS):
                head[i + 1].markdown(f'<div class="avail-head">{lab}</div>', unsafe_allow_html=True)
            for r, team in enumerate(teams):
                row = st.columns([2.4] + [1] * 8, vertical_alignment="center")
                row[0].markdown(f'<div class="avail-label">{esc(team)}</div>', unsafe_allow_html=True)
                for c in range(8):
                    cur = st.session_state.avail.get(f"{r},{c}", _av_default(r, c))
                    row[c + 1].button(AV_SYMBOL[cur], key=f"av_{cur}_{r}_{c}", on_click=_cycle, args=(r, c, cur),
                                      help=["Available", "Preferred", "Unavailable"][cur], disabled=not supported)
    if not teams:
        st.info("Add teams in the Teams step to set their availability.")


def _preference_row(title: str, desc: str, key: str, kind: str, rng) -> None:
    with st.container(key=f"row_pref_{key}"):
        c = st.columns([4, 1.6, 1], vertical_alignment="center")
        c[0].markdown(f'<div class="row-title">{esc(title)}</div><div class="row-sub">{esc(desc)}</div>', unsafe_allow_html=True)
        if kind == "num":
            c[1].number_input(title, rng[0], rng[1], key=key, label_visibility="collapsed")
        else:
            c[1].selectbox(title, LEVELS, key=key, label_visibility="collapsed")
        c[2].toggle("Enabled", key=f"{key}_on")


def _preferences() -> None:
    with st.container(border=True, key="prefs"):
        section_label("Hard rules")
        _preference_row("Minimum rest time (min)", "A team must have at least this long between matches.", "pref_rest", "num", (0, 480))
        _preference_row("Maximum matches per day", "Upper limit of matches for any one team in a day.", "pref_max", "num", (1, 10))
        section_label("Priorities")
        _preference_row("Balance early and late slots", "Share less desirable times fairly between teams.", "pref_early", "lvl", None)
        _preference_row("Minimize venue changes", "Keep each team at the same venue where possible.", "pref_venue", "lvl", None)


def _body(step: int) -> None:
    [_details, _teams, _venues, _dates, _availability, _preferences][step]()


def _error(step: int) -> str | None:
    s = st.session_state
    if step == 0 and s.t_format != SUPPORTED_FORMAT:
        return (f"Only single round robin is supported by the scheduling backend right now; "
                f"choose “{SUPPORTED_FORMAT}” to continue.")
    if step == 0 and not s.t_name.strip():
        return "Enter a tournament name to continue."
    if step == 1 and len(s.teams) < 2:
        return "Add at least two teams to continue."
    if step == 3 and s.d_end < s.d_start:
        return "The end date must not be before the start date."
    if step == 3 and s.d_close <= s.d_open:
        return "Daily end must be later than daily start."
    return None


def _finalize() -> str | None:
    """Build, validate and activate the wizard's tournament as the backend dataset.

    Delegates to :func:`backend_bridge.activate_created_dataset`, which leaves the
    previously active dataset untouched on failure, drops stale results only
    after a successful activation, and skips re-activation when the wizard is
    unchanged (so Streamlit reruns do not rebuild the dataset).
    """
    _, error = backend_bridge.activate_created_dataset(st.session_state, st.session_state)
    return error


def render() -> None:
    step = st.session_state.setup_step
    error = _error(step)
    if step == len(CREATE_STEPS) - 1 and error is None:
        error = _finalize()
    setup_shell(mode="create", step_key="setup_step", steps=CREATE_STEPS, headings=CREATE_HEADINGS,
                body=_body, error=error)
