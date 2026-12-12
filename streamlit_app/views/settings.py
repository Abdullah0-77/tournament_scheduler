import streamlit as st
from components.ui import page_header, btn, nav_bar, key_values
from state import go, validate_selection

ALGO_NAMES = {"Greedy": "Greedy Baseline", "GA": "Genetic Algorithm",
              "MA": "Memetic Algorithm", "BOTH": "Greedy Baseline + GA + MA"}


def render() -> None:
    s = st.session_state
    page_header("Algorithm settings", "Adjust the objective weights used by the search, then generate a schedule.")
    main, side = st.columns([2.2, 1], gap="large")
    with main:
        with st.container(border=True, key="panel_objective"):
            st.subheader("Objective weights")
            st.caption("Relative importance of each goal. Hard constraints always take priority over these weights.")
            a, b = st.columns(2, gap="medium")
            a.slider("Rest-time fairness", 0, 100, key="w_rest", help="Even out recovery time between matches across teams.")
            b.slider("Venue utilization", 0, 100, key="w_venue", help="Reduce idle time at venues.")
            a.slider("Time-slot balance", 0, 100, key="w_slot", help="Share early and late matches fairly.")
            b.slider("Schedule compactness", 0, 100, key="w_compact", help="Limit gaps within each day.")
    with side:
        with st.container(border=True, key="panel_runsummary"):
            st.subheader("Run summary")
            rows = [("Algorithm", ALGO_NAMES.get(s.algorithm, s.algorithm)),
                    ("Hard rules enabled", int(s.pref_rest_on) + int(s.pref_max_on))]
            key_values(rows)
            errors = validate_selection()
            if errors:
                st.error("These settings cannot be run:\n\n" + "\n".join(f"- {e}" for e in errors))
            btn("Generate schedule", "settings_generate", "primary", "arrow",
                on_click=go, args=("generate",), kwargs={"gen_requested": True}, full=True)
    nav_bar(back=("Back to algorithm", "settings_back", "algorithm"))
