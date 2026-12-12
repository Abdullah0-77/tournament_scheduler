"""Two-column setup workspace (step list + content + Back/Continue) shared by the Create and Upload flows."""
import streamlit as st
from components.ui import md, page_header, btn
from state import go


def _set_step(key: str, i: int) -> None:
    st.session_state[key] = i


def _back(key: str) -> None:
    if st.session_state[key] > 0:
        st.session_state[key] -= 1
    else:
        go("home")


def _next(key: str, last: int, finish: str) -> None:
    if st.session_state[key] < last:
        st.session_state[key] += 1
    else:
        go(finish)


def setup_shell(*, mode: str, step_key: str, steps: list[str], headings, body, error: str | None = None,
                finish: str = "review") -> None:
    step = st.session_state[step_key]
    side, main = st.columns([1, 4], gap="large")
    with side:
        md(f'<div class="side-title">{"Tournament setup" if mode == "create" else "Dataset import"}</div>')
        with st.container(key="side_steps"):
            for i, label in enumerate(steps):
                kind = "active" if i == step else "complete" if i < step else "todo"
                st.button(label, key=f"side_{kind}_{i}", type="tertiary", on_click=_set_step, args=(step_key, i),
                          disabled=i > step, icon=":material/check:" if kind == "complete" else None)
    with main:
        page_header(headings[step][0], headings[step][1], f"Step {step + 1} of {len(steps)}")
        body(step)
        if error:
            st.warning(error, icon=":material/warning:")
        st.divider()
        left, _, right = st.columns([1.3, 2.4, 1.6])
        last = len(steps) - 1
        with left:
            btn("Back", "setup_back", "ghost", "back", on_click=_back, args=(step_key,), full=True)
        with right:
            btn("Review tournament" if step == last else "Continue", "setup_next", "primary", "arrow",
                on_click=_next, args=(step_key, last, finish), disabled=bool(error), full=True)
