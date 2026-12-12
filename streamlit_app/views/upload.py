"""Upload flow – a dataset archive is safely extracted, validated and activated
through the real backend, then previewed from the active dataset."""
import pandas as pd
import streamlit as st
from components.setup import setup_shell
from components.ui import esc, section_label
from data import UPLOAD_STEPS, UPLOAD_HEADINGS
import backend_bridge

# Files a dataset archive must provide (the seven CSVs plus config.json).
REQUIRED_FILES = [
    ("teams.csv", "team_id, team_name, minimum_rest_hours"),
    ("matches.csv", "match_id, team_a, team_b"),
    ("venues.csv", "venue_id, venue_name"),
    ("time_slots.csv", "slot_id, slot_number, start_time"),
    ("team_availability.csv", "team_id, date, slot_id, is_available"),
    ("venue_availability.csv", "venue_id, date, slot_id, is_available"),
    ("preferences.csv", "team_id, preferred_slot, preferred_venue, preference_weight"),
    ("config.json", "dataset configuration (timezone, dates, counts, …)"),
]


def _clear() -> None:
    """Drop the selected file. A ready dataset stays active; only the file is cleared."""
    s = st.session_state
    root = (s.upload_result or {}).get("upload_root")
    if root and root != s.active_upload_root:
        notice = backend_bridge.cleanup_upload_root(root)
        if notice:
            s.upload_notice = notice
    s.up_name = None
    s.up_bytes = None
    s.upload_result = None
    s.uploader_gen += 1


def _load_upload() -> dict:
    """Extract, validate and activate the current upload once per file (cached by content)."""
    s = st.session_state
    return backend_bridge.process_upload(s, name=s.up_name, data=s.up_bytes)


def _step_upload() -> None:
    s = st.session_state
    with st.container(border=True, key="panel_upload"):
        if not s.up_name:
            f = st.file_uploader("Tournament dataset", type=["csv", "zip"], key=f"uploader_{s.uploader_gen}",
                                 help="ZIP archive containing the dataset files. Maximum 25 MB.")
            if f is not None:
                s.up_name, s.up_bytes = f.name, f.getvalue()
                s.upload_result = None
                s.upload_notice = None
                st.rerun()
        else:
            c = st.columns([6, 1.2], vertical_alignment="center")
            c[0].markdown(f'<div class="row-title">{esc(s.up_name)}</div><div class="row-sub">{len(s.up_bytes) / 1024:.1f} KB</div>',
                          unsafe_allow_html=True)
            c[1].button("Remove", key="ghost_clear_file", type="secondary", icon=":material/close:", on_click=_clear)

    section_label("Accepted format")
    st.markdown(
        "- **File type:** a `.zip` archive holding the dataset folder.\n"
        "- **Contents:** all seven CSV files below plus `config.json`, directly in the archive root "
        "(a single enclosing folder is also accepted).\n"
        "- **Optional:** a `feasible_schedule.csv` reference used to seed the optimizer.\n"
        "- **Validation:** the backend checks the full dataset structure before it is activated. "
        "Your previous dataset stays active if the upload fails.")
    with st.expander("Required files and columns"):
        st.dataframe(pd.DataFrame(REQUIRED_FILES, columns=["File", "Required columns"]), hide_index=True)


def _render_ready(validation: dict) -> None:
    meta = validation.get("metadata") or {}
    m = st.columns(5)
    m[0].metric("Teams", meta.get("num_teams", "—"))
    m[1].metric("Matches", meta.get("num_matches", "—"))
    m[2].metric("Venues", meta.get("num_venues", "—"))
    m[3].metric("Dates", meta.get("num_dates", "—"))
    m[4].metric("Time slots", meta.get("num_slots", "—"))
    st.success("Dataset validated and activated. It is now the active scheduling dataset.")
    if meta.get("has_reference_schedule"):
        st.info("A feasible_schedule.csv reference was found and will seed the optimizer.")


def _step_validation() -> None:
    result = _load_upload()
    status = result["status"]
    if status == "ready":
        _render_ready(result["validation"])
        return
    validation = result.get("validation") or {}
    errors = validation.get("errors") or ([result["error"]] if result.get("error") else [])
    if status == "invalid":
        st.error("The uploaded dataset failed backend validation. Fix the problems below and upload it again.")
        for err in errors:
            st.markdown(f"- {esc(err)}", unsafe_allow_html=True)
        if validation.get("error_type"):
            st.caption(f"Backend error type: {validation['error_type']}")
    elif status == "incomplete":
        st.error("The archive is missing required dataset files.")
        if result.get("error"):
            st.markdown(f"- {esc(result['error'])}", unsafe_allow_html=True)
    else:
        st.error(result.get("error") or "The dataset could not be loaded. Upload a valid ZIP archive.")


def _step_preview() -> None:
    s = st.session_state
    context = s.backend_context
    tables = {name: table for name, table in (context.data.items() if context is not None else [])
              if isinstance(table, pd.DataFrame)}
    st.text_input("Search records", placeholder="Search records", key="up_query")
    q = s.up_query
    if not tables:
        st.info("No active dataset tables are available to preview.")
        return
    selected = st.selectbox("Table", list(tables), format_func=lambda name: f"{name}.csv", key="up_table")
    df = tables[selected]
    if q:
        df = df[df.astype(str).apply(lambda row: row.str.contains(q, case=False, regex=False).any(), axis=1)]
    st.caption(f"{len(df)} rows · {len(tables[selected].columns)} columns"
               + (" (first 200 shown)" if len(df) > 200 else ""))
    st.dataframe(df.head(200), hide_index=True)


def _constraint_row(title: str, key: str) -> None:
    with st.container(key=f"row_c_{key}"):
        c = st.columns([4, 1.6, 1], vertical_alignment="center")
        c[0].markdown(f'<div class="row-title">{esc(title)}</div>', unsafe_allow_html=True)
        c[1].text_input(title, key=key, label_visibility="collapsed")
        c[2].toggle("Enabled", key=f"{key}_on")


def _step_constraints() -> None:
    with st.container(border=True, key="panel_constraints"):
        section_label("Hard rules")
        _constraint_row("Minimum rest time", "c_rest")
        _constraint_row("Maximum matches per day", "c_max")
        section_label("Priorities")
        _constraint_row("Balance venue usage", "c_vbal")
        _constraint_row("Balance early and late slots", "c_slot")


def _body(step: int) -> None:
    [_step_upload, _step_validation, _step_preview, _step_constraints][step]()


def render() -> None:
    s = st.session_state
    if s.upload_notice:
        st.error(s.upload_notice)
        s.upload_notice = None
    err = None
    if s.upload_step == 0 and not s.up_name:
        err = "Upload a ZIP archive of your dataset to continue."
    elif s.upload_step == 1 and _load_upload()["status"] != "ready":
        err = "Resolve the validation issues above before continuing."
    setup_shell(mode="upload", step_key="upload_step", steps=UPLOAD_STEPS, headings=UPLOAD_HEADINGS, body=_body, error=err)
