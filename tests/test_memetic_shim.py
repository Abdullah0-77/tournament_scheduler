from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CANONICAL_MA = REPOSITORY_ROOT / "memetic_algorithm.py"
CANONICAL_RUNNER = REPOSITORY_ROOT / "run_ma_experiments.py"


def _run_isolated(source: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", source],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"


def _canonical_ma_assertions() -> str:
    return f"""
from pathlib import Path
import memetic_algorithm
import sys

canonical = Path({str(CANONICAL_MA)!r}).resolve()
assert Path(memetic_algorithm.__file__).resolve() == canonical
assert memetic_algorithm.__name__ == "memetic_algorithm"
assert sys.modules["memetic_algorithm"] is memetic_algorithm
assert memetic_algorithm.MAConfig().ls_max_evals == 150
assert memetic_algorithm.MAConfig().ls_patience == 60
assert memetic_algorithm.MAConfig().ls_evals_per_generation == 600
canonical_modules = [
    module
    for module in sys.modules.values()
    if getattr(module, "__file__", None)
    and Path(module.__file__).resolve() == canonical
]
assert canonical_modules == [memetic_algorithm]
"""


def test_ma_import_resolves_to_project_module() -> None:
    source = _canonical_ma_assertions() + f"""
first_import = memetic_algorithm
import memetic_algorithm as second_import

assert first_import is second_import
assert sys.modules["memetic_algorithm"] is first_import
"""
    _run_isolated(source)


def test_project_runner_forwards_patience_without_running_ma() -> None:
    source = f"""
from pathlib import Path
import run_ma_experiments as runner
import sys

canonical_runner = Path({str(CANONICAL_RUNNER)!r}).resolve()
assert Path(runner.__file__).resolve() == canonical_runner

calls = []
runner.run_all_ma_experiments = lambda *args, **kwargs: calls.append((args, kwargs))
runner.print_comparison = lambda *args, **kwargs: None

sys.argv = ["run_ma_experiments"]
runner.main()
default_config = calls[-1][0][2]
assert default_config["ls_max_evals"] == 150
assert default_config["ls_patience"] == 60
assert default_config["ls_evals_per_generation"] == 600

sys.argv = [
    "run_ma_experiments",
    "--ls-max-evals", "240",
    "--ls-patience", "17",
    "--ls-evals-per-generation", "321",
    "--strategy", "best",
    "--quiet",
]
runner.main()
custom_config = calls[-1][0][2]
assert custom_config["ls_max_evals"] == 240
assert custom_config["ls_patience"] == 17
assert custom_config["ls_evals_per_generation"] == 321
assert custom_config["ls_strategy"] == "best"
assert custom_config["verbose"] is False
assert len(calls) == 2
"""
    _run_isolated(source)
