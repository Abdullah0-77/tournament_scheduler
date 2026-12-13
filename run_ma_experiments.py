"""Compatibility entrypoint for the canonical MA experiment runner."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_BACKEND_DIR = (Path(__file__).resolve().parent / "tournament_scheduler-main").resolve()
_BACKEND_PATH = str(_BACKEND_DIR)

while _BACKEND_PATH in sys.path:
    sys.path.remove(_BACKEND_PATH)
sys.path.insert(0, _BACKEND_PATH)

_CANONICAL = _BACKEND_DIR / "run_ma_experiments.py"

_spec = importlib.util.spec_from_file_location("_tsm_run_ma_experiments", _CANONICAL)
_module = importlib.util.module_from_spec(_spec)
sys.modules["_tsm_run_ma_experiments"] = _module
_spec.loader.exec_module(_module)


if __name__ == "__main__":
    _module.main()
