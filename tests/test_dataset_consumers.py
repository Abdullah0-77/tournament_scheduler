from __future__ import annotations

import ast
import json
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPOSITORY_ROOT / "experiments" / "analysis" / "ga_vs_ma_analysis (1).ipynb"


def _assigned_expression(source: str, name: str) -> str:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if any(isinstance(target, ast.Name) and target.id == name for target in node.targets):
            return ast.unparse(node.value)
    raise AssertionError(f"Notebook does not assign {name}")


def test_analysis_notebook_uses_backend_datasets_and_keeps_project_outputs() -> None:
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_cells = [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]
    path_cell = next(source for source in code_cells if "BACKEND_ROOT = ROOT" in source)
    benchmark_cell = next(source for source in code_cells if "dataset_folder = BACKEND_ROOT" in source)
    output_cell = next(source for source in code_cells if "RESULTS_DIR = ROOT" in source)

    assert _assigned_expression(path_cell, "BACKEND_ROOT") == "ROOT / 'tournament_scheduler-main'"
    assert _assigned_expression(benchmark_cell, "dataset_folder") == "BACKEND_ROOT / folder"
    assert _assigned_expression(output_cell, "RESULTS_DIR") == "ROOT / 'outputs' / 'analysis'"
