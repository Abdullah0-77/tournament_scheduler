"""Compatibility shim (package).

The canonical ``scheduling`` package lives in the bundled backend at
``tournament_scheduler-main/scheduling/``. This file contains no logic of its
own: it loads the canonical package (pointing its ``__path__`` at the canonical
directory) so that ``import scheduling`` and every
``from scheduling... import ...`` resolve to the single canonical backend.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_CANONICAL = _HERE.parent / "tournament_scheduler-main" / "scheduling"

_spec = importlib.util.spec_from_file_location(
    __name__,
    _CANONICAL / "__init__.py",
    submodule_search_locations=[str(_CANONICAL)],
)
_module = importlib.util.module_from_spec(_spec)
sys.modules[__name__] = _module
_spec.loader.exec_module(_module)
