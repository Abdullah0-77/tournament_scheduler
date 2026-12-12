from collections.abc import Mapping
import json
from pathlib import Path
import pandas as pd

BACKEND_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = BACKEND_ROOT / "dataset"

CSV_FILES = [
    "teams", "matches", "venues", "time_slots",
    "team_availability", "venue_availability", "preferences",
]

REQUIRED_COLUMNS = {
    "teams": {"team_id", "team_name", "minimum_rest_hours"},
    "matches": {"match_id", "team_a", "team_b"},
    "venues": {"venue_id", "venue_name"},
    "time_slots": {"slot_id", "slot_number", "start_time"},
    "team_availability": {"team_id", "date", "slot_id", "is_available"},
    "venue_availability": {"venue_id", "date", "slot_id", "is_available"},
    "preferences": {"team_id", "preferred_slot", "preferred_venue", "preference_weight"},
}

NON_EMPTY_TABLES = (
    "teams", "matches", "venues", "time_slots",
    "team_availability", "venue_availability",
)


def resolve_dataset_folder(folder: str | Path | None = "dataset") -> Path:
    """Resolve a dataset directory path predictably across working directories."""
    if folder is None:
        resolved = DEFAULT_DATASET_DIR
    else:
        if isinstance(folder, str) and not folder.strip():
            raise ValueError("Dataset folder path must not be empty.")
        candidate = Path(folder)
        if candidate.is_absolute() or candidate.exists():
            resolved = candidate
        else:
            bundled = BACKEND_ROOT / candidate
            if bundled.exists():
                resolved = bundled
            else:
                raise FileNotFoundError(
                    f"Dataset directory not found: '{candidate}' (also checked '{bundled}')."
                )

    if not resolved.exists():
        raise FileNotFoundError(f"Dataset directory not found: '{resolved}'.")
    if not resolved.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: '{resolved}'.")
    return resolved.resolve()


def load_dataset(folder="dataset"):
    folder = resolve_dataset_folder(folder)

    required_files = [f"{name}.csv" for name in CSV_FILES] + ["config.json"]
    missing_files = [fname for fname in required_files if not (folder / fname).is_file()]
    if missing_files:
        raise FileNotFoundError(
            f"Dataset directory '{folder}' is missing required file(s): {', '.join(missing_files)}"
        )

    data = {}

    for name in CSV_FILES:
        data[name] = pd.read_csv(folder / f"{name}.csv")

    try:
        with open(folder / "config.json", encoding="utf-8") as f:
            data["config"] = json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"Invalid config.json in '{folder}': {exc}") from exc

    reference = folder / "feasible_schedule.csv"
    data["feasible_schedule"] = pd.read_csv(reference) if reference.exists() else None

    validate_dataset(data)
    return data


def validate_dataset(data):
    if not isinstance(data, Mapping):
        raise TypeError("Dataset must be a mapping containing CSV DataFrames and 'config'.")

    missing_keys = [k for k in [*CSV_FILES, "config"] if k not in data]
    if missing_keys:
        raise ValueError(f"Dataset dictionary is missing required key(s): {missing_keys}")

    if not isinstance(data["config"], Mapping):
        raise ValueError("Dataset 'config' must be a JSON object / mapping.")

    for name in CSV_FILES:
        table = data[name]
        if not isinstance(table, pd.DataFrame):
            raise TypeError(f"Dataset entry '{name}' must be a pandas DataFrame.")
        missing_cols = sorted(REQUIRED_COLUMNS[name] - set(table.columns))
        if missing_cols:
            raise ValueError(f"{name}.csv missing required columns: {missing_cols}")

    for name in NON_EMPTY_TABLES:
        if data[name].empty:
            raise ValueError(f"{name}.csv must contain at least one row.")

    teams = data["teams"]
    matches = data["matches"]

    # 1. Missing values
    for name in CSV_FILES:
        if data[name].isnull().any().any():
            raise ValueError(f"Missing values found in {name}.csv")

    # 2. Duplicate IDs
    if teams["team_id"].duplicated().any():
        raise ValueError("Duplicate team IDs found.")
    if matches["match_id"].duplicated().any():
        raise ValueError("Duplicate match IDs found.")
    if data["venues"]["venue_id"].duplicated().any():
        raise ValueError("Duplicate venue IDs found.")
    if data["time_slots"]["slot_id"].duplicated().any():
        raise ValueError("Duplicate slot IDs found.")

    # 3. Matches must refer to existing teams
    team_ids = set(teams["team_id"])
    used_ids = set(matches["team_a"]) | set(matches["team_b"])
    if not used_ids <= team_ids:
        raise ValueError(f"Matches refer to unknown teams: {used_ids - team_ids}")
    if (matches["team_a"] == matches["team_b"]).any():
        raise ValueError("Matches cannot pair a team against itself.")

    # 4. Single Round Robin: n(n-1)/2 matches, every pair exactly once
    n = len(teams)
    if len(matches) != n * (n - 1) // 2:
        raise ValueError("Number of matches is not n(n-1)/2.")

    pairs = {frozenset(p) for p in zip(matches["team_a"], matches["team_b"])}
    if len(pairs) != len(matches):
        raise ValueError("Some team pairings are repeated.")
