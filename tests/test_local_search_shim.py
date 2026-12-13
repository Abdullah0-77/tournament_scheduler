from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPOSITORY_ROOT / "tournament_scheduler-main"
CANONICAL_MODULE = BACKEND_DIR / "local_search.py"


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


def _canonical_module_assertions() -> str:
    return f"""
from pathlib import Path
import local_search
import sys

canonical = Path({str(CANONICAL_MODULE)!r}).resolve()
assert Path(local_search.__file__).resolve() == canonical
assert local_search.__name__ == "local_search"
assert sys.modules["local_search"] is local_search
for name in (
    "Chromosome",
    "LSConfig",
    "LSStats",
    "NeighborhoodContext",
    "reassign_resource",
    "swap_within_round",
    "swap_rounds",
    "generate_neighbor",
    "local_search",
):
    assert hasattr(local_search, name)
"""


def test_import_from_repository_root_uses_canonical_module() -> None:
    _run_isolated_import(_canonical_module_assertions())


def test_backend_directory_first_on_sys_path_uses_canonical_module() -> None:
    source = f"""
import sys
sys.path.insert(0, {str(BACKEND_DIR)!r})
""" + _canonical_module_assertions()
    _run_isolated_import(source)


def test_root_shim_preserves_module_identity_and_canonical_resolution() -> None:
    source = f"""
from pathlib import Path
import local_search
import sys

first_import = local_search
canonical = Path({str(CANONICAL_MODULE)!r}).resolve()
assert Path(first_import.__file__).resolve() == canonical
sys.path.insert(0, {str(BACKEND_DIR)!r})
import local_search as second_import

assert first_import is second_import
assert sys.modules["local_search"] is first_import
canonical_modules = [
    module
    for module in sys.modules.values()
    if getattr(module, "__file__", None)
    and Path(module.__file__).resolve() == canonical
]
assert canonical_modules == [first_import]
""" + _canonical_module_assertions()
    _run_isolated_import(source)
