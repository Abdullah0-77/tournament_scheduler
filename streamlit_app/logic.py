"""Small derived-value helpers shared by Review / Create (no UI)."""
import datetime as dt
import streamlit as st


def venue_courts() -> int:
    return sum(v["courts"] for v in st.session_state.venues if v["available"])


def n_days() -> int:
    return max(0, (st.session_state.d_end - st.session_state.d_start).days + 1)


def slots_per_day() -> int:
    s = st.session_state
    window = (dt.datetime.combine(dt.date.today(), s.d_close) - dt.datetime.combine(dt.date.today(), s.d_open)).seconds // 60
    if s.d_close <= s.d_open:
        return 0
    per_court = window // max(1, s.t_duration + s.t_buffer)
    return per_court * venue_courts()


def total_slots() -> int:
    return slots_per_day() * n_days()


def expected_matches() -> int:
    n = len(st.session_state.teams)
    rr = n * (n - 1) // 2
    fmt = st.session_state.t_format
    if fmt == "Double round robin":
        return rr * 2
    if fmt == "Knockout":
        return max(0, n - 1)
    if fmt == "Group stage":
        a = n // 2
        b = n - a
        return a * (a - 1) // 2 + b * (b - 1) // 2
    return rr


def fmt_date_range() -> str:
    s = st.session_state
    a, b = s.d_start, s.d_end
    if a == b:
        return a.strftime("%b %d, %Y")
    return f"{a.strftime('%b %d')}–{b.strftime('%d, %Y')}" if a.month == b.month else f"{a.strftime('%b %d')} – {b.strftime('%b %d, %Y')}"
