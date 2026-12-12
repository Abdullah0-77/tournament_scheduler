"""TournaPro – Tournament Scheduler (Streamlit interface).

Run with:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="Sports Tournament Scheduling", page_icon="assets/favicon.png",
                   layout="wide", initial_sidebar_state="collapsed")

import state                                    # noqa: E402
from components import ui, layout               # noqa: E402
from views import (home, create, upload, review, algorithm, settings,   # noqa: E402
                   generate, results, comparison, final)

ROUTES = {
    "home": home.render, "create": create.render, "upload": upload.render, "review": review.render,
    "algorithm": algorithm.render, "settings": settings.render, "generate": generate.render,
    "results": results.render, "comparison": comparison.render, "final": final.render,
}

state.init()
ui.load_css()

# Prepare and cache the scheduling backend once per session. This never runs an
# algorithm and never writes a dataset; a failure is non-blocking so the
# existing pages keep rendering.
if state.ensure_backend() == "failed":
    st.error("Backend initialization failed — the scheduling engine is unavailable. "
             "The interface stays usable, but scheduling features are disabled.")
    st.caption(st.session_state.backend_error or "")

layout.header()
if st.session_state.page != "home":
    layout.stepper()
ROUTES[st.session_state.page]()
