import streamlit as st
from components.ui import page_header, nav_bar
from data import ALGORITHMS
from backend_bridge import UnsupportedAlgorithmError, algorithms_for_selection


def _pick(code: str) -> None:
    """Store the chosen algorithm, refusing any choice the backend cannot run."""
    try:
        algorithms_for_selection(code)
    except UnsupportedAlgorithmError:
        return
    st.session_state.algorithm = code


def render() -> None:
    page_header("Choose an algorithm", "Select how the schedule will be searched for. Parameters are set on the next page.")
    cols = st.columns(len(ALGORITHMS), gap="medium")
    for col, (code, title, approach, copy, points) in zip(cols, ALGORITHMS):
        sel = st.session_state.algorithm == code
        with col:
            with st.container(border=True, key=f"algo_{'sel_' if sel else ''}{code}"):
                st.subheader(title)
                st.caption(approach)
                st.write(copy)
                st.markdown("".join(f"- {p}\n" for p in points))
                st.button("Selected" if sel else "Select", key=f"secondary_pick_{code}", on_click=_pick, args=(code,),
                          type="primary" if sel else "secondary", icon=":material/check:" if sel else None,
                          width="stretch")
    nav_bar(back=("Back to review", "algo_back", "review"), forward=("Algorithm settings", "algo_next", "settings"))
