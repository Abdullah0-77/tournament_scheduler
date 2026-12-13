"""Central session-state definition. Widgets read/write these keys directly."""
import datetime as dt

import streamlit as st

import backend_bridge
from data import CREATE_STEPS, TEAMS_SEED

DEFAULTS = {
    "page": "home",
    "algorithm": "BOTH",
    "compare_selected": "MA",
    "setup_step": 0,
    "upload_step": 0,
    "uploader_gen": 0,
    # step 0 – details
    "t_name": "Summer Championship 2025", "t_sport": "Basketball", "t_format": "Round robin",
    "t_tz": "UTC−05:00 Eastern Time", "t_duration": 60, "t_buffer": 15, "t_notes": "",
    "teams": list(TEAMS_SEED), "new_team": "",
    "venues": [{"name": "Arena North", "courts": 2, "hours": "08:00–18:00", "available": True},
               {"name": "Central Pavilion", "courts": 2, "hours": "09:00–20:00", "available": True}],
    "d_start": dt.date(2025, 6, 14), "d_end": dt.date(2025, 6, 15),
    "d_open": dt.time(9, 0), "d_close": dt.time(18, 0),
    "pref_rest": 90, "pref_rest_on": True, "pref_max": 3, "pref_max_on": True,
    "pref_early": "High", "pref_early_on": True, "pref_venue": "Medium", "pref_venue_on": True,
    "preset": "Balanced",
    "s_pop": 80, "s_gen": 120, "s_mut": 12, "s_local": 25,
    "w_rest": 90, "w_venue": 70, "w_slot": 80, "w_compact": 65,
    "gen_progress": 4,
    "view": "table", "query": "",
    # upload flow
    "up_name": None, "up_bytes": None,
    "c_rest": "90 min", "c_rest_on": True, "c_max": "3 matches", "c_max_on": True,
    "c_vbal": "High", "c_vbal_on": True, "c_slot": "Medium", "c_slot_on": True,
    # backend initialization (owned by backend_bridge.bootstrap_backend)
    "backend_status": "not_initialized",  # not_initialized | initializing | ready | failed
    "backend_error": None,
    "backend_context": None,              # SchedulingContext (data/problem/instance/metadata)
    "backend_validation": None,           # backend validate_dataset() outcome
    # active dataset identity; stale results are keyed off dataset_key
    "dataset_source": "default",          # "default" | "uploaded" | "created"
    "dataset_name": "Bundled default dataset",
    "dataset_key": "default",
    "active_dataset_dir": None,           # dataset folder of the active upload (None while default/created is active)
    "active_upload_root": None,           # extraction root owning the active upload (removed whole on replace)
    "created_signature": None,            # content hash of the active created dataset
    "upload_result": None,                # cached upload load result, keyed by content (SHA-256) signature
    "upload_notice": None,                # transient message when a removed upload could not restore the default
    # run identity (populated when algorithms run; wired in a later phase)
    "gen_requested": False,               # set only by an explicit Generate click
    "run_counter": 0,
    "results": None,                      # latest successful run (keyed by dataset_key)
    "last_run": None,                     # outcome of the most recent attempt (success or failure)
    "selected_schedule": None,
}


def init() -> None:
    if "avail" in st.session_state:
        # A session on the removed preview step should return to Dates, not finalize implicitly.
        if st.session_state.get("setup_step") == 4:
            st.session_state["setup_step"] = 3
        del st.session_state["avail"]

    for k, v in DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v if not isinstance(v, (list, dict)) else type(v)(v)
    st.session_state["setup_step"] = max(0, min(st.session_state["setup_step"], len(CREATE_STEPS) - 1))
    # Streamlit discards widget state when a widget is not rendered on a run.
    # Re-assigning every key keeps values alive while the user moves between pages.
    for k in DEFAULTS:
        st.session_state[k] = st.session_state[k]


def go(page: str, **extra) -> None:
    """on_click callback: change page (and optionally sub-step)."""
    st.session_state.page = page
    for k, v in extra.items():
        st.session_state[k] = v
    if page == "generate":
        st.session_state.gen_progress = 4


def ensure_backend(force: bool = False) -> str:
    """Load, validate and cache the default scheduling context once.

    Delegates to :func:`backend_bridge.bootstrap_backend` so the logic stays
    testable without Streamlit. It never runs an algorithm and never writes a
    dataset; repeated calls (Streamlit reruns) reuse the cached context.
    Returns ``"ready"`` or ``"failed"``.
    """
    return backend_bridge.bootstrap_backend(st.session_state, force=force)


def new_dataset_key(source: str) -> str:
    """Return a unique identity for a newly activated dataset."""
    return backend_bridge.new_dataset_key(source)


def current_results():
    """Return the stored run outcome, or ``None`` when it is stale/missing.

    Results are tied to the dataset they were produced from, so switching
    datasets makes the stored results stale and they are never reported as the
    latest run.
    """
    return backend_bridge.current_results(st.session_state)


def selected_algorithms() -> list[str]:
    """Backend algorithm names the current selection stands for (no substitution)."""
    return backend_bridge.algorithms_for_selection(st.session_state.algorithm)


def validate_selection() -> list[str]:
    """Return validation errors for the current selection (empty when valid)."""
    return backend_bridge.validate_selection(st.session_state)


def request_generation() -> None:
    """on_click callback: record an explicit request to generate a schedule."""
    backend_bridge.request_generation(st.session_state)


def consume_generation_request() -> bool:
    """Return ``True`` once per explicit request so reruns never re-execute."""
    return backend_bridge.consume_generation_request(st.session_state)


def execute_selection():
    """Run the selected algorithm(s) on the active dataset (see backend_bridge)."""
    return backend_bridge.execute_selection(st.session_state)
