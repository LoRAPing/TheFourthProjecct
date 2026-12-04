import json
from pathlib import Path
from typing import cast

import pytest

from kant4.finetune.train.settings import SftRunSettings

NOTEBOOK_PATH = (
    Path(__file__).resolve().parents[3]
    / "src"
    / "kant4"
    / "finetune"
    / "train"
    / "lora_sft.ipynb"
)
SETTINGS_BUILD_LINE = "settings = SftRunSettings(**RUN_SETTINGS)"
COMPARISON_CELL_ARGUMENTS = (
    "settings",
    "tokenizer",
    "prepared",
    "session_report",
    "attempt_result",
)
COMPARISON_TABLE_ROWS = [{"optimizer": "adamw_torch"}, {"optimizer": "adamw_8bit"}]
RAG_IMPORT_PACKAGES = ('"pydantic', '"redis', '"psycopg[binary,pool]')
COMMENTED_PRINT_PREFIXES = ("# print", "# pprint", "# from pprint")


def read_code_cell_containing(marker: str) -> str:
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    matching_sources = [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code" and marker in "".join(cell["source"])
    ]
    assert len(matching_sources) == 1, marker
    return matching_sources[0]


def run_comparison_cell(
    run_comparison: bool, comparison_calls: list[tuple[object, ...]]
) -> object:
    def record_comparison_call(*arguments: object) -> str:
        comparison_calls.append(arguments)
        return "optimizer_comparison"

    def build_stub_table_rows(comparison: object) -> list[dict[str, str]]:
        return COMPARISON_TABLE_ROWS

    cell_namespace: dict[str, object] = {
        "RUN_OPTIMIZER_COMPARISON": run_comparison,
        "run_optimizer_comparison": record_comparison_call,
        "build_comparison_table_rows": build_stub_table_rows,
        **{argument_name: argument_name for argument_name in COMPARISON_CELL_ARGUMENTS},
    }
    exec(read_code_cell_containing("run_optimizer_comparison("), cell_namespace)
    return cell_namespace["comparison_view"]


def test_settings_cell_defaults_to_adamw_torch_with_comparison_switched_off() -> None:
    cell_namespace: dict[str, object] = {"SftRunSettings": SftRunSettings}

    exec(read_code_cell_containing("RUN_SETTINGS = {"), cell_namespace)
    exec(SETTINGS_BUILD_LINE, cell_namespace)

    settings = cell_namespace["settings"]
    assert cell_namespace["RUN_OPTIMIZER_COMPARISON"] is False
    assert isinstance(settings, SftRunSettings)
    assert settings.optimizer == "adamw_torch"
    assert settings.max_total_tokens == 4096
    assert settings.include_over_limit_samples is True


def test_install_cell_installs_packages_needed_to_import_rag() -> None:
    install_cell = read_code_cell_containing("%pip install")

    assert all(package_name in install_cell for package_name in RAG_IMPORT_PACKAGES)


def test_notebook_has_no_commented_out_print_lines() -> None:
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_lines = [
        line.strip()
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
        for line in "".join(cell["source"]).splitlines()
    ]

    assert not [
        line for line in code_lines if line.startswith(COMMENTED_PRINT_PREFIXES)
    ]


def test_comparison_cell_skips_comparison_when_switch_is_off() -> None:
    comparison_calls: list[tuple[object, ...]] = []

    comparison_view = run_comparison_cell(False, comparison_calls)

    assert comparison_calls == []
    assert isinstance(comparison_view, dict)
    skipped_view = cast(dict[str, str], comparison_view)
    assert skipped_view["skipped"] == "RUN_OPTIMIZER_COMPARISON = False"
    assert "RUN_OPTIMIZER_COMPARISON = True" in skipped_view["next"]


def test_comparison_cell_runs_comparison_and_shows_table_when_switch_is_on() -> None:
    pandas = pytest.importorskip("pandas")
    comparison_calls: list[tuple[object, ...]] = []

    comparison_view = run_comparison_cell(True, comparison_calls)

    assert comparison_calls == [COMPARISON_CELL_ARGUMENTS]
    pandas.testing.assert_frame_equal(
        comparison_view, pandas.DataFrame(COMPARISON_TABLE_ROWS)
    )
