import ast
import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from kant4.finetune.train.settings import SftRunSettings
from kant4.finetune.train.source_checks import describe_unconfirmed_source_rows
from kant4.finetune.train.source_statuses import SourceStatusRow

NOTEBOOK_PATH = (
    Path(__file__).resolve().parents[3]
    / "src"
    / "kant4"
    / "finetune"
    / "train"
    / "lora_sft_8bit.ipynb"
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
RAG_IMPORT_PACKAGES = ('"pydantic', '"redis', '"psycopg[binary,pool]', '"qdrant-client')
COMMENTED_PRINT_PREFIXES = ("# print", "# pprint", "# from pprint")
HUB_CELL_ARGUMENTS = ("settings", "run_paths", "prepared")
SKIPPED_OUTCOME = "건너뛴 이유"
COMMIT_SHA_SUMMARY_LINE = (
    '"huggingface_commit_sha": run_manifest["huggingface_commit_sha"],'
)
SUMMARY_VIEW_NAME = "summary_view"
SUMMARY_RUN_MANIFEST: dict[str, object] = {
    "status": "completed",
    "training_steps": 3,
    "checkpoint_path": "checkpoint-3",
    "huggingface_commit_sha": None,
}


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
    assert settings.run_name_prefix == "LJS"
    assert (settings.hub_repo_id, settings.hub_branch) == (
        "aicampusLLM/team01",
        "smoke-test",
    )


def test_settings_cell_defaults_to_smoke_stage_without_index_file() -> None:
    cell_namespace: dict[str, object] = {"SftRunSettings": SftRunSettings}

    exec(read_code_cell_containing("RUN_SETTINGS = {"), cell_namespace)
    exec(SETTINGS_BUILD_LINE, cell_namespace)

    settings = cell_namespace["settings"]
    assert isinstance(settings, SftRunSettings)
    assert settings.training_stage == "smoke"
    assert settings.index_chunks_path is None


def return_skipped_outcome(*arguments: object) -> str:
    return SKIPPED_OUTCOME


@pytest.mark.parametrize(
    ("call_marker", "result_name"),
    [
        ("hub_publish = publish_to_hub(", "hub_publish"),
        ("hub_reload = verify_hub_reload(", "hub_reload"),
    ],
)
def test_hub_cells_keep_outcome_as_last_line_to_show_skip_reason_or_sha(
    call_marker: str, result_name: str
) -> None:
    hub_cell = read_code_cell_containing(call_marker)
    cell_namespace: dict[str, object] = {
        "publish_to_hub": return_skipped_outcome,
        "verify_hub_reload": return_skipped_outcome,
        **{argument_name: argument_name for argument_name in HUB_CELL_ARGUMENTS},
    }

    exec(hub_cell, cell_namespace)

    assert cell_namespace[result_name] == SKIPPED_OUTCOME
    assert hub_cell.splitlines()[-1] == result_name


def test_summary_cell_shows_uploaded_commit_sha() -> None:
    summary_cell = read_code_cell_containing("read_run_manifest(run_paths")

    assert COMMIT_SHA_SUMMARY_LINE in summary_cell


def read_summary_run_manifest(run_manifest_path: object) -> dict[str, object]:
    return SUMMARY_RUN_MANIFEST


def build_derived_status_rows(row_count: int) -> list[SourceStatusRow]:
    return [
        SourceStatusRow(
            row_number=row_number,
            source="SK하이닉스_사업보고서.md",
            status="derived_unconfirmed",
            included=True,
        )
        for row_number in range(1, row_count + 1)
    ]


def run_summary_cell(status_rows: list[SourceStatusRow]) -> dict[str, object]:
    summary_tree = ast.parse(read_code_cell_containing("read_run_manifest(run_paths"))
    shown_expression = summary_tree.body[-1]
    assert isinstance(shown_expression, ast.Expr)
    summary_tree.body[-1] = ast.Assign(
        targets=[ast.Name(id=SUMMARY_VIEW_NAME, ctx=ast.Store())],
        value=shown_expression.value,
    )
    cell_namespace: dict[str, object] = {
        "read_run_manifest": read_summary_run_manifest,
        "describe_unconfirmed_source_rows": describe_unconfirmed_source_rows,
        "run_paths": SimpleNamespace(run_manifest_path="m", run_dir="run"),
        "final_adapter_dir": "final_adapter",
        "prepared": SimpleNamespace(
            dataset_manifest={"source_status_rows": status_rows}
        ),
    }
    exec(
        compile(ast.fix_missing_locations(summary_tree), "summary", "exec"),
        cell_namespace,
    )
    summary_view = cell_namespace[SUMMARY_VIEW_NAME]
    assert isinstance(summary_view, dict)
    return cast(dict[str, object], summary_view)


def test_summary_cell_shows_unconfirmed_file_name_rows_of_smoke_run() -> None:
    smoke_view = run_summary_cell(build_derived_status_rows(18))
    confirmed_view = run_summary_cell([])

    assert smoke_view["unconfirmed_source_rows"] == "미확인 파일명 18행"
    assert confirmed_view["unconfirmed_source_rows"] is None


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
