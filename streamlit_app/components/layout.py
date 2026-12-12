"""App header and workflow step indicator."""
import streamlit as st
from data import WORKFLOW
from state import go
from components.ui import esc


def header() -> None:
    page = st.session_state.page
    with st.container(key="app_header"):
        left, right = st.columns([1, 2], vertical_alignment="center")
        left.button("Tourna:blue[Pro]", key="nav_brand", type="tertiary", on_click=go, args=("home",))
        if page != "home":
            name = st.session_state.t_name or "Untitled tournament"
            right.markdown(f'<div class="header-tournament">Tournament: <b>{esc(name)}</b></div>', unsafe_allow_html=True)


def stepper() -> None:
    page = st.session_state.page
    norm = {"upload": "create", "settings": "algorithm", "comparison": "results"}.get(page, page)
    current = next(i for i, (_, p) in enumerate(WORKFLOW) if p == norm)
    with st.container(key="stepper"):
        cols = st.columns(len(WORKFLOW))
        for i, (label, target) in enumerate(WORKFLOW):
            state = "current" if i == current else "done" if i < current else "todo"
            cols[i].button(
                f"{i + 1}. {label}" if state != "done" else label, key=f"step_{state}_{i}", type="tertiary",
                on_click=go, args=(target,), disabled=i > current,
                icon=":material/check:" if state == "done" else None,
            )
