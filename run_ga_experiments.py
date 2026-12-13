"""Compatibility shim (entry point).

The canonical experiment runner lives in the bundled backend at
``tournament_scheduler-main/run_ga_experiments.py``. ``python
run_ga_experiments.py`` still works unchanged; this shim contains no logic of its
own and simply runs the canonical entry point.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_CANONICAL = Path(__file__).resolve().parent / "tournament_scheduler-main" / "run_ga_experiments.py"

_spec = importlib.util.spec_from_file_location("_tsm_run_ga_experiments", _CANONICAL)
_module = importlib.util.module_from_spec(_spec)
sys.modules["_tsm_run_ga_experiments"] = _module
_spec.loader.exec_module(_module)


if __name__ == "__main__":
    _module.main()
