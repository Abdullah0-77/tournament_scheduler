"""Static seed data and UI copy. MATCHES and SEASON_COMPARISON are SAMPLE data, not algorithm output."""

TEAMS_SEED = ["Northside Hawks", "Riverside United", "Metro Lions", "East Bay Comets",
              "Summit Athletic", "Harbor City FC", "West End Rovers", "Central Strikers"]

# id, team A, team B, date, time, venue, court
MATCHES = [
    ["M01", "Northside Hawks", "Riverside United", "Sat, Jun 14", "09:00", "Arena North", "Court 1"],
    ["M02", "Metro Lions", "East Bay Comets", "Sat, Jun 14", "09:00", "Arena North", "Court 2"],
    ["M03", "Summit Athletic", "Harbor City FC", "Sat, Jun 14", "10:30", "Central Pavilion", "Court 1"],
    ["M04", "West End Rovers", "Central Strikers", "Sat, Jun 14", "10:30", "Central Pavilion", "Court 2"],
    ["M05", "Northside Hawks", "Metro Lions", "Sat, Jun 14", "13:00", "Arena North", "Court 1"],
    ["M06", "Riverside United", "East Bay Comets", "Sat, Jun 14", "13:00", "Arena North", "Court 2"],
    ["M07", "Harbor City FC", "West End Rovers", "Sun, Jun 15", "09:30", "Central Pavilion", "Court 1"],
    ["M08", "Summit Athletic", "Central Strikers", "Sun, Jun 15", "09:30", "Central Pavilion", "Court 2"],
]

# (label, page) – order of the top stepper
WORKFLOW = [("Setup", "create"), ("Review", "review"), ("Algorithm", "algorithm"),
            ("Generate", "generate"), ("Results", "results"), ("Finalize", "final")]

CREATE_STEPS = ["Details", "Teams", "Venues", "Dates & slots", "Availability", "Preferences"]
UPLOAD_STEPS = ["Upload", "Validation", "Preview", "Constraints"]

CREATE_HEADINGS = [
    ("Tournament details", "Name, sport, format and match timing."),
    ("Teams", "Add the participating teams. Sample teams are preloaded; edit or remove them."),
    ("Venues", "Define each venue, its courts and its opening hours."),
    ("Dates and time slots", "Set the tournament window and the daily playing hours."),
    ("Availability", "Mark when teams are available, preferred or unavailable."),
    ("Scheduling preferences", "Set the rules and priorities the schedule should follow."),
]
UPLOAD_HEADINGS = [
    ("Upload dataset", "Import a CSV or ZIP file with tournament data."),
    ("Validation", "Review problems found in the file before continuing."),
    ("Preview", "Check the imported records."),
    ("Constraints", "Choose which rules apply to this dataset."),
]

# Each entry is an independently selectable algorithm, in ascending run time.
# The code in position 0 maps 1:1 onto a backend selection in
# backend_bridge.ALGORITHM_CHOICES; selecting one runs only that algorithm.
ALGORITHMS = [
    ("Greedy", "Greedy Baseline", "Fast constructive heuristic",
     "Places every match in the earliest feasible slot. No search is performed.",
     ["Fastest option", "No tunable parameters", "Useful as a reference"]),
    ("GA", "Genetic Algorithm", "Evolutionary search",
     "Evolves a population of candidate schedules toward better constraint satisfaction.",
     ["Broad global search", "Many tunable parameters", "Lower run time than GA + MA"]),
    ("MA", "Memetic Algorithm", "Evolutionary search with local refinement",
     "Genetic search combined with local improvement of promising candidates.",
     ["Refines individual schedules", "Adds local-search settings", "Higher run time than GA"]),
    ("BOTH", "Compare all three", "Greedy Baseline, GA and MA",
     "Runs the Greedy baseline, GA and MA on the same dataset so their results can be compared side by side.",
     ["Runs Greedy + GA + MA", "Enables the comparison step", "Longest run time"]),
]

SEASON_COMPARISON = [
    ("Overall score", "76.6", "91.2", "94.8"), ("Hard conflicts", "4", "0", "0"),
    ("Rest fairness", "68%", "89%", "94%"), ("Venue utilization", "76%", "85%", "87%"),
    ("Time-slot balance", "72%", "88%", "91%"), ("Venue changes", "14", "8", "6"),
]
