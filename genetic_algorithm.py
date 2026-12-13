"""Compatibility shim.

The canonical implementation of this module lives in the bundled backend at
``tournament_scheduler-main/genetic_algorithm.py``. This file contains no
algorithm logic of its own: it loads the canonical module and hands it back so
that existing root-level imports (``import genetic_algorithm`` /
``from genetic_algorithm import ...``) keep working while resolving to the
single canonical backend.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_CANONICAL = Path(__file__).resolve().parent / "tournament_scheduler-main" / "genetic_algorithm.py"

_spec = importlib.util.spec_from_file_location(__name__, _CANONICAL)
_module = importlib.util.module_from_spec(_spec)
sys.modules[__name__] = _module
_spec.loader.exec_module(_module)
