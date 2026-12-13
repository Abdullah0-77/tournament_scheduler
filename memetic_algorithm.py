"""Compatibility shim for the canonical backend memetic algorithm."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_CANONICAL = Path(__file__).resolve().parent / "tournament_scheduler-main" / "memetic_algorithm.py"

_spec = importlib.util.spec_from_file_location(__name__, _CANONICAL)
_module = importlib.util.module_from_spec(_spec)
sys.modules[__name__] = _module
_spec.loader.exec_module(_module)
