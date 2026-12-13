from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPOSITORY_ROOT / "tournament_scheduler-main"
CANONICAL_LOADER = BACKEND_DIR / "data_loader.py"


def _run_isolated_import(source: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", source],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"


def _canonical_loader_assertions() -> str:
    return f"""
from pathlib import Path
import data_loader
import sys

canonical = Path({str(CANONICAL_LOADER)!r}).resolve()
assert Path(data_loader.__file__).resolve() == canonical
assert data_loader.__name__ == "data_loader"
assert sys.modules["data_loader"] is data_loader
assert callable(data_loader.load_dataset)
assert callable(data_loader.validate_dataset)
assert data_loader.CSV_FILES
assert data_loader.DEFAULT_DATASET_DIR == Path({str(BACKEND_DIR / "dataset")!r})
assert callable(data_loader.resolve_dataset_folder)
"""


def test_import_from_repository_root_uses_canonical_loader() -> None:
    _run_isolated_import(_canonical_loader_assertions())


def test_backend_directory_first_on_sys_path_uses_canonical_loader() -> None:
    source = f"""
import sys
sys.path.insert(0, {str(BACKEND_DIR)!r})
""" + _canonical_loader_assertions()
    _run_isolated_import(source)


def test_root_shim_then_backend_path_preserves_single_module_identity() -> None:
    source = f"""
from pathlib import Path
import data_loader
import sys

first_import = data_loader
canonical = Path({str(CANONICAL_LOADER)!r}).resolve()
assert Path(first_import.__file__).resolve() == canonical
sys.path.insert(0, {str(BACKEND_DIR)!r})
import data_loader as second_import

assert first_import is second_import
assert sys.modules["data_loader"] is first_import
canonical_modules = [
    module
    for module in sys.modules.values()
    if getattr(module, "__file__", None)
    and Path(module.__file__).resolve() == canonical
]
assert canonical_modules == [first_import]
""" + _canonical_loader_assertions()
    _run_isolated_import(source)
