from pathlib import Path

import pytest

from kant4.app.cli import target_dataset_command
from kant4.app.cli.exit_codes import EXIT_INVALID_INPUT
from kant4.app.cli.target_dataset_command import (
    parse_target_dataset_arguments,
    run_make_target_dataset_command,
)
from kant4.finetune.dataset.make_target_dataset.make_target_dataset import (
    DEFAULT_INPUT_PATH,
    DEFAULT_OUTPUT_PATH,
    DEFAULT_TARGET_IDS_PATH,
)

STUB_BUILD_EXIT_CODE = 1


def install_recording_builder(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[Path, Path, Path]]:
    received_paths: list[tuple[Path, Path, Path]] = []

    def build_stub_target_dataset(
        input_path: Path, output_path: Path, target_ids_path: Path
    ) -> int:
        received_paths.append((input_path, output_path, target_ids_path))
        return STUB_BUILD_EXIT_CODE

    monkeypatch.setattr(
        target_dataset_command, "build_target_dataset", build_stub_target_dataset
    )
    return received_paths


def test_parse_target_dataset_arguments_defaults_to_module_paths() -> None:
    target_dataset_arguments = parse_target_dataset_arguments([])
    assert target_dataset_arguments.input == DEFAULT_INPUT_PATH
    assert target_dataset_arguments.output == DEFAULT_OUTPUT_PATH
    assert target_dataset_arguments.ids == DEFAULT_TARGET_IDS_PATH


def test_parse_target_dataset_arguments_reads_every_path_option(
    tmp_path: Path,
) -> None:
    target_dataset_arguments = parse_target_dataset_arguments(
        [
            "--input",
            str(tmp_path / "source.jsonl"),
            "--output",
            str(tmp_path / "target.jsonl"),
            "--ids",
            str(tmp_path / "ids.json"),
        ]
    )
    assert target_dataset_arguments.input == tmp_path / "source.jsonl"
    assert target_dataset_arguments.output == tmp_path / "target.jsonl"
    assert target_dataset_arguments.ids == tmp_path / "ids.json"


def test_run_make_target_dataset_command_passes_paths_and_returns_build_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    received_paths = install_recording_builder(monkeypatch)
    exit_code = run_make_target_dataset_command(
        ["--input", str(tmp_path / "source.jsonl"), "--ids", str(tmp_path / "ids.json")]
    )
    assert exit_code == STUB_BUILD_EXIT_CODE
    assert received_paths == [
        (tmp_path / "source.jsonl", DEFAULT_OUTPUT_PATH, tmp_path / "ids.json")
    ]


@pytest.mark.parametrize("arguments", [["--unknown"], ["--input"], ["extra"]])
def test_run_make_target_dataset_command_exits_2_without_building_for_bad_arguments(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
) -> None:
    received_paths = install_recording_builder(monkeypatch)
    assert run_make_target_dataset_command(arguments) == EXIT_INVALID_INPUT
    assert received_paths == []
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "python -m kant4.app.cli make-target-dataset" in captured.err
