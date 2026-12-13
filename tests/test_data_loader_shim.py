from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CANONICAL_LOADER = REPOSITORY_ROOT / "data_loader.py"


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
assert data_loader.DEFAULT_DATASET_DIR == Path({str(REPOSITORY_ROOT / "dataset")!r})
assert callable(data_loader.resolve_dataset_folder)
"""


def test_import_from_repository_root_uses_canonical_loader() -> None:
    _run_isolated_import(_canonical_loader_assertions())


def test_root_import_preserves_single_module_identity() -> None:
    source = f"""
from pathlib import Path
import data_loader
import sys

first_import = data_loader
canonical = Path({str(CANONICAL_LOADER)!r}).resolve()
assert Path(first_import.__file__).resolve() == canonical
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
