# TournaPro – Tournament Scheduler (Streamlit interface)

    pip install -r requirements.txt
    streamlit run app.py

Requires Streamlit 1.50 or newer.

## Status of the data

The interface is connected to the real TournaPro scheduling backend (Greedy baseline, Genetic Algorithm,
Memetic Algorithm) through `backend_bridge.py`, which is the only module that imports the backend.

- **Setup, Upload, Review, Algorithm, Settings** use real session state and real validation.
- **Create / Upload** activate a dataset the backend has validated; a failed operation keeps the previously
  active dataset and its stored results.
- **Generate** runs the selected algorithm(s) on the active dataset — `Greedy`, `GA`, `MA`, or `BOTH` (which runs
  all three). Algorithms run only when you press Generate; navigating between pages never runs them.
- **Results, Comparison and Final schedule** show the results of the most recent successful attempt on the active
  dataset. When the active dataset changes, those results are treated as stale and hidden. Missing values are
  shown as `Unavailable` and are never replaced with sample data or zeros.
- Conflict counts, rest gaps and per-team match counts on Results/Final are recomputed from the schedule rows and
  the current session preferences; they are UI checks and are not the authoritative backend hard-constraint metrics.
- The uploaded dataset is parsed, validated, and activated for scheduling.

## Structure

- `app.py` – page config, CSS loading, header, step indicator, router
- `state.py` – all `st.session_state` keys and the `go()` navigation callback
- `data.py`, `logic.py` – seed/sample data and derived setup values (slots, expected matches)
- `components/` – `ui.py` (page header, buttons, Back/Continue bar), `layout.py` (header, step indicator),
  `setup.py` (step list + form shell), `schedule.py` (schedule metrics)
- `views/` – one module per screen
- `styles/style.css` – the only stylesheet; colours and widget borders come from `.streamlit/config.toml`
