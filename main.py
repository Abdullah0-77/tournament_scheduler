"""Compatibility shim (entry point).

The canonical CLI entry point lives in the bundled backend at
``tournament_scheduler-main/main.py``. ``run.bat`` and ``python main.py`` still
work unchanged; this shim contains no CLI logic of its own and simply runs the
canonical entry point.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_CANONICAL = Path(__file__).resolve().parent / "tournament_scheduler-main" / "main.py"

_spec = importlib.util.spec_from_file_location("_tsm_main", _CANONICAL)
_module = importlib.util.module_from_spec(_spec)
sys.modules["_tsm_main"] = _module
_spec.loader.exec_module(_module)


if __name__ == "__main__":
    _module.main()
