# Tournament Scheduler

## التشغيل على Windows

1. ثبّت Python 3.10 أو أحدث.
2. شغّل `setup.bat` مرة واحدة لإنشاء البيئة الافتراضية وتثبيت الاعتماديات.
3. شغّل `run.bat` لتشغيل البرنامج.

أو من PowerShell بعد الإعداد:

```powershell
.venv\Scripts\python.exe main.py
```

## إضافة مكتبة جديدة

أضف اسم المكتبة إلى `requirements.txt`، ثم شغّل:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

الاعتمادية الخارجية الحالية هي `pandas`.

## Validation and fitness API

The validation and fitness code is under `scheduling/`:

```python
from scheduling import fitness, load_instance, validate

instance = load_instance("dataset")
schedule = [
    {"match_id": "M001", "round_id": 1, "date": "2027-01-01",
     "slot_id": "S1", "venue_id": "V01"},
]
hard = validate(schedule, instance)
score = fitness(schedule, instance)  # defaults: 0.40 / 0.30 / 0.30
```

`validate` reports `H1`–`H6`, `H_total`, `H6_shortfall_hours`, `feasible`, and
`errors`. `fitness` reports the weighted score and `S1`–`S3`; malformed assignments
return `status="invalid_candidate"` with no fitness/soft penalty. Input CSVs are loaded
and structurally checked before candidate scoring.

Run the specification tests with:

```powershell
.runtime\python.exe -m pytest
```

Run the 100-schedule sensitivity check with:

```powershell
.runtime\python.exe -m scheduling.sensitivity
```

Search attainable ranges for S1-S3 using three seeds and 20,000 one-field proposals
per search direction with:

```powershell
.runtime\python.exe -m scheduling.attainable_range
```

Use `scheduling.export.experiment_row` and `export_experiment_results` to write
`experiment_results.csv` with the required per-run columns.

### Optional scoring and calendar modes

- `preference_mode` accepts `strict` (default; both requested fields must match) or
  `partial` (each matching field earns half credit when both are named).
- `s1_mode` accepts `jain_cv` (default) or `min_rest`. `s1_target_factor` defaults
  to `2.0` and controls the min-rest reference: team minimum rest × this factor.
- `round_dates_fixed` defaults to `false`. When enabled, round dates come from
  `feasible_schedule.csv`; without it, `round_interval_hours` and an optional
  `first_round_date` (otherwise the first availability date) define them.
- `fitness(..., auto_normalize_weights=True)` explicitly scales non-negative weights
  to sum to one. The default remains strict validation.

Run sensitivity across strict/partial preferences and Jain-CV/min-rest S1 modes with:

```powershell
.runtime\python.exe -m scheduling.sensitivity
```

On the 18-team benchmark, `FIXED_ROUNDS` plus fixed round dates prevents H2: each
team plays at most once per round. It also prevents H6: with the configured 48-hour
round interval, 08:00–17:00 slots, and 90-minute matches, the minimum possible rest
gap across rounds is 37.5 hours, above the 24-hour requirement. The supplied 43.5-hour
figure does not match these slot settings. Generated instances keep round dates
unfixed by default, so date assignments can produce H2 and H6 violations.

### Configuration notes for team agreement

- `tournament_scheduler-main/dataset/config.json` sets `rounds_fixed: true` for the supplied 18-team benchmark;
  fixed-round mismatches are invalid candidates because H1–H6 define no separate
  round-violation counter. Generated/custom instances must set this field explicitly.
- The source preferences identify a team, not a match. The named setting
  `preference_evaluation: "per_team_match"` expands each preference row over every
  scheduled match involving that team. A team preference is unmet if either named
  field differs. Confirm this expansion rule with the team.
- The source CSV timestamps contain no timezone. With `timezone: null`, they are
  interpreted as one consistent, timezone-free tournament-local clock. Set an IANA
  timezone in config to enable timezone-aware/DST-checked timestamps.
- The original 18-team benchmark configuration may omit `timezone` and
  `preference_evaluation`; in that case it uses a timezone-free clock and
  `per_team_match` preference evaluation for compatibility. Other instances should
  define these settings when preferences are present.
- Slot-specific `duration_minutes` is used when present; otherwise the configured
  `match_duration_minutes` is used.
- Default fitness weights and lambda are fixed by the specification. Custom weights
  must be non-negative, finite, sum to one, and cannot all be zero.
