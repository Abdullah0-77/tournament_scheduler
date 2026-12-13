from __future__ import annotations

import csv
import shutil
import sys
from pathlib import Path

import pytest

import data_loader
import dataset_generator
import genetic_algorithm as ga_module
import scheduling.attainable_range as attainable_range_module
import scheduling.instance as instance_module
import scheduling.sensitivity as sensitivity_module
import memetic_algorithm as ma_module
from data_loader import (
    BACKEND_ROOT,
    DEFAULT_DATASET_DIR,
    load_dataset,
    resolve_dataset_folder,
    resolve_dataset_path,
)


REPOSITORY_ROOT = BACKEND_ROOT.parent


class _StopAfterDatasetResolution(Exception):
    pass


def _set_team_name(folder: Path, team_name: str) -> None:
    teams_path = folder / "teams.csv"
    with teams_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    rows[1][1] = team_name
    with teams_path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(rows)


def _assert_team_name(folder: Path, team_name: str) -> None:
    data = load_dataset(folder)
    team_id = data["teams"].iloc[0]["team_id"]
    assert data["teams"].iloc[0]["team_name"] == team_name
    instance = instance_module.load_instance(folder)
    assert instance.teams[team_id].team_name == team_name


def _capture_cli_dataset_path(
    module, monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> Path:
    resolved_paths: list[Path] = []

    def stop_after_resolution(folder: str | Path) -> None:
        resolved_paths.append(Path(folder))
        raise _StopAfterDatasetResolution

    monkeypatch.setattr(module, "load_instance", stop_after_resolution)
    monkeypatch.setattr(sys, "argv", [module.__name__, *args])
    with pytest.raises(_StopAfterDatasetResolution):
        module.main()
    assert len(resolved_paths) == 1
    return resolved_paths[0]


def _mock_benchmark_paths(
    monkeypatch: pytest.MonkeyPatch, module, backend_root: Path
) -> None:
    original_resolver = module.resolve_dataset_path

    def resolve_benchmark_path(folder: str | Path | None = None) -> Path:
        if folder in {"dataset_8", "dataset_12"}:
            return (backend_root / folder).resolve()
        return original_resolver(folder)

    monkeypatch.setattr(module, "resolve_dataset_path", resolve_benchmark_path)


@pytest.mark.parametrize("cwd_kind", ["repository", "backend", "unrelated"])
def test_default_dataset_is_backend_relative_from_any_cwd(
    cwd_kind: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    if cwd_kind == "repository":
        cwd = REPOSITORY_ROOT
    elif cwd_kind == "backend":
        cwd = BACKEND_ROOT
    else:
        cwd = tmp_path / "unrelated"
        cwd.mkdir()

    monkeypatch.chdir(cwd)

    assert resolve_dataset_folder() == DEFAULT_DATASET_DIR
    assert len(load_dataset()["teams"]) == 18
    assert len(instance_module.load_instance().teams) == 18


def test_absolute_custom_dataset_path_is_preserved(
    tmp_path: Path,
) -> None:
    custom = tmp_path / "absolute_custom"
    shutil.copytree(DEFAULT_DATASET_DIR, custom)
    _set_team_name(custom, "absolute-custom-marker")

    assert resolve_dataset_folder(custom) == custom.resolve()
    _assert_team_name(custom, "absolute-custom-marker")


def test_relative_custom_dataset_path_is_backend_root_relative(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    backend_root = tmp_path / "backend"
    custom = backend_root / "custom_instance"
    shutil.copytree(DEFAULT_DATASET_DIR, custom)
    _set_team_name(custom, "backend-root-marker")
    unrelated_cwd = tmp_path / "unrelated"
    unrelated_cwd.mkdir()
    cwd_custom = unrelated_cwd / "custom_instance"
    shutil.copytree(DEFAULT_DATASET_DIR, cwd_custom)
    _set_team_name(cwd_custom, "cwd-marker")
    monkeypatch.setattr(data_loader, "BACKEND_ROOT", backend_root)
    monkeypatch.chdir(unrelated_cwd)

    assert resolve_dataset_folder("custom_instance") == custom.resolve()
    _assert_team_name(Path("custom_instance"), "backend-root-marker")


def test_loaders_resolve_default_to_the_same_absolute_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    resolved_paths: list[Path] = []
    original_resolver = data_loader.resolve_dataset_path

    def record_resolved_path(folder: str | Path | None = None) -> Path:
        resolved = original_resolver(folder)
        resolved_paths.append(resolved)
        return resolved

    monkeypatch.setattr(data_loader, "resolve_dataset_path", record_resolved_path)
    monkeypatch.setattr(instance_module, "resolve_dataset_path", record_resolved_path)

    load_dataset()
    instance_module.load_instance()

    assert resolved_paths == [DEFAULT_DATASET_DIR, DEFAULT_DATASET_DIR]


@pytest.mark.parametrize(
    "module",
    [sensitivity_module, attainable_range_module],
    ids=["sensitivity", "attainable-range"],
)
def test_cli_default_argument_resolves_to_canonical_dataset(
    module, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _capture_cli_dataset_path(module, monkeypatch, []) == DEFAULT_DATASET_DIR


@pytest.mark.parametrize(
    "module",
    [sensitivity_module, attainable_range_module],
    ids=["sensitivity", "attainable-range"],
)
def test_cli_absolute_custom_path_is_preserved(
    module, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    custom = tmp_path / "absolute-custom"
    custom.mkdir()

    resolved = _capture_cli_dataset_path(module, monkeypatch, ["--dataset", str(custom)])

    assert resolved == custom.resolve()


@pytest.mark.parametrize(
    "module",
    [sensitivity_module, attainable_range_module],
    ids=["sensitivity", "attainable-range"],
)
def test_cli_relative_custom_path_uses_backend_root(
    module, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    backend_root = tmp_path / "backend"
    custom = backend_root / "relative-custom"
    custom.mkdir(parents=True)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    (cwd / "relative-custom").mkdir()
    monkeypatch.setattr(data_loader, "BACKEND_ROOT", backend_root)
    monkeypatch.chdir(cwd)

    resolved = _capture_cli_dataset_path(
        module, monkeypatch, ["--dataset", "relative-custom"]
    )

    assert resolved == custom.resolve()


@pytest.mark.parametrize(
    "module",
    [sensitivity_module, attainable_range_module],
    ids=["sensitivity", "attainable-range"],
)
def test_cli_help_documents_relative_path_base(
    module, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", [module.__name__, "--help"])

    with pytest.raises(SystemExit) as exc_info:
        module.main()

    help_text = " ".join(capsys.readouterr().out.split())
    assert exc_info.value.code == 0
    assert "canonical backend root" in help_text
    assert "not the current working directory" in help_text


@pytest.mark.parametrize("folder", ["dataset_8", "dataset_12"])
def test_relative_benchmark_paths_remain_distinct(
    folder: str,
) -> None:
    resolved = resolve_dataset_folder(folder)

    assert resolved == (BACKEND_ROOT / folder).resolve()
    assert resolved != DEFAULT_DATASET_DIR
    assert resolve_dataset_path(folder) == resolved


def test_ga_benchmark_paths_reach_generation_and_execution_mocks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    backend_root = tmp_path / "backend"
    _mock_benchmark_paths(monkeypatch, ga_module, backend_root)
    generated: list[Path] = []
    executed: dict[str, Path] = {}

    def fake_generate_instance(folder: str, **kwargs) -> None:
        generated.append(Path(folder))

    def fake_run_experiment(
        dataset_folder: str, instance_id: str, config, output_dir: str
    ) -> dict[str, str]:
        executed[instance_id] = Path(dataset_folder)
        return {"instance_id": instance_id}

    monkeypatch.setattr(dataset_generator, "generate_instance", fake_generate_instance)
    monkeypatch.setattr(ga_module, "run_experiment", fake_run_experiment)
    monkeypatch.setattr(ga_module, "_save_experiment_summary", lambda *args: None)

    ga_module.run_all_experiments(
        output_dir=str(tmp_path / "ga-output"),
        seeds=[7],
        config_overrides={"verbose": False},
    )

    expected_benchmarks = {
        "8_teams": (backend_root / "dataset_8").resolve(),
        "12_teams": (backend_root / "dataset_12").resolve(),
        "18_teams": DEFAULT_DATASET_DIR,
    }
    assert generated == [expected_benchmarks["8_teams"], expected_benchmarks["12_teams"]]
    assert {
        instance_id.split("_seed", maxsplit=1)[0]: path
        for instance_id, path in executed.items()
    } == expected_benchmarks


def test_ma_benchmark_paths_reach_generation_and_execution_mocks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    backend_root = tmp_path / "backend"
    _mock_benchmark_paths(monkeypatch, ma_module, backend_root)
    generated: list[Path] = []
    executed: dict[str, Path] = {}

    def fake_generate_instance(folder: str, **kwargs) -> None:
        generated.append(Path(folder))

    def fake_run_ma_experiment(
        dataset_folder: str, instance_id: str, config, output_dir: str, save_per_run: bool
    ) -> dict[str, object]:
        executed[instance_id] = Path(dataset_folder)
        return {"instance_id": instance_id, "feasible": False, "best_fitness": None}

    monkeypatch.setattr(dataset_generator, "generate_instance", fake_generate_instance)
    monkeypatch.setattr(ma_module, "run_ma_experiment", fake_run_ma_experiment)

    ma_module.run_all_ma_experiments(
        output_dir=str(tmp_path / "ma-output"),
        seeds=[7],
        config_overrides={"verbose": False},
    )

    expected_benchmarks = {
        "8_teams": (backend_root / "dataset_8").resolve(),
        "12_teams": (backend_root / "dataset_12").resolve(),
        "18_teams": DEFAULT_DATASET_DIR,
    }
    assert generated == [expected_benchmarks["8_teams"], expected_benchmarks["12_teams"]]
    assert {
        instance_id.split("_seed", maxsplit=1)[0]: path
        for instance_id, path in executed.items()
    } == expected_benchmarks
