import ast
import json
import re
from pathlib import Path

import pytest

from kant4.finetune.train.settings import SftRunSettings

SOURCE_ROOT = Path(__file__).resolve().parents[3] / "src"
NOTEBOOK_PATH = SOURCE_ROOT / "kant4" / "finetune" / "train" / "lora_sft.ipynb"
SETTINGS_BUILD_LINE = "settings = SftRunSettings(**RUN_SETTINGS)"
NF4_WRAPPER_CALLS = (
    "run_nf4_profile_attempt(",
    "resume_nf4_run(",
    "verify_nf4_local_reload(",
    "verify_nf4_hub_reload(",
    "run_nf4_optimizer_comparison(",
)
EIGHT_BIT_CALLS = (
    "run_profile_attempt(",
    "resume_run(",
    "verify_local_reload(",
    "verify_hub_reload(",
    "run_optimizer_comparison(",
)
MAGIC_PREFIX = "%"
GUIDE_TITLE_PREFIX = "# 학습 전 설정"
OVERVIEW_TITLE = "## 노트북 개요와 실행 순서"
MULTIPLICATION_SIGN = "\N{MULTIPLICATION SIGN}"
GUIDE_DEFAULT_TEXTS = (
    "`adamw_8bit`",
    f"`2{MULTIPLICATION_SIGN}8`",
    f"`1{MULTIPLICATION_SIGN}16`",
    "`64/64`",
    "`1e-4`",
    "`3687`",
    "`4096`",
    "`25`",
    "`903`",
    "nf4-b2x8-r64",
)
GUIDE_BULLET_HEAD_PATTERN = re.compile(r"^- ((?:`[^`]+`·?)+):", re.MULTILINE)
BACKTICK_NAME_PATTERN = re.compile(r"`([^`]+)`")
SECTION_TITLES = (
    "## 2. 설치",
    "## 3. 저장소 준비",
    "## 4. import",
    "## 5. 세션 점검",
    "## 6. 토크나이저 로드",
    "## 7. 데이터 준비",
    "## 8. 4bit 학습 시도",
    "## 9. 재개",
    "## 10. 재개 차단 확인",
    "## 11. 최종 저장과 로컬 재로드",
    "## 12. (별도 실행) Hub 업로드",
    "## 13. (별도 실행) Hub 고정 커밋 재로드",
    "## 14. 결과 요약",
    "## 15. (선택 실행) Optimizer 비교 실험",
)


def read_cells(cell_type: str) -> list[str]:
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    return [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == cell_type
    ]


def read_code_cell_containing(marker: str) -> str:
    matching_sources = [source for source in read_cells("code") if marker in source]
    assert len(matching_sources) == 1, marker
    return matching_sources[0]


def read_all_cells() -> list[tuple[str, str]]:
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    return [(cell["cell_type"], "".join(cell["source"])) for cell in notebook["cells"]]


def execute_settings_cell(training_stage: str) -> dict[str, object]:
    settings_cell = read_code_cell_containing("RUN_SETTINGS = {").replace(
        'TRAINING_STAGE = "smoke"', f"TRAINING_STAGE = {training_stage!r}"
    )
    cell_namespace: dict[str, object] = {"SftRunSettings": SftRunSettings}
    exec(settings_cell, cell_namespace)
    return cell_namespace


def read_run_settings_keys() -> set[str]:
    run_settings = execute_settings_cell("smoke")["RUN_SETTINGS"]
    assert isinstance(run_settings, dict)
    return {str(setting_key) for setting_key in run_settings}


def list_guide_bullet_names() -> set[str]:
    guide_source = read_all_cells()[0][1]
    return {
        setting_name
        for bullet_head in GUIDE_BULLET_HEAD_PATTERN.findall(guide_source)
        for setting_name in BACKTICK_NAME_PATTERN.findall(bullet_head)
    }


def build_stage_settings(training_stage: str) -> SftRunSettings:
    cell_namespace = execute_settings_cell(training_stage)
    exec(SETTINGS_BUILD_LINE, cell_namespace)
    settings = cell_namespace["settings"]
    assert isinstance(settings, SftRunSettings)
    return settings


def list_module_names(module_path: str) -> set[str]:
    module_file = SOURCE_ROOT.joinpath(*module_path.split(".")).with_suffix(".py")
    module_tree = ast.parse(module_file.read_text(encoding="utf-8"))
    defined_names: set[str] = set()
    for statement in module_tree.body:
        if isinstance(statement, ast.FunctionDef | ast.ClassDef):
            defined_names.add(statement.name)
        elif isinstance(statement, ast.ImportFrom):
            defined_names.update(
                alias.asname or alias.name for alias in statement.names
            )
        elif isinstance(statement, ast.Assign):
            defined_names.update(
                target.id
                for target in statement.targets
                if isinstance(target, ast.Name)
            )
    return defined_names


def test_notebook_keeps_sections_two_to_fifteen_after_guide_and_overview() -> None:
    markdown_titles = [source.splitlines()[0] for source in read_cells("markdown")]

    assert markdown_titles[0].startswith(GUIDE_TITLE_PREFIX)
    assert "4bit NF4 QLoRA" in markdown_titles[0]
    assert markdown_titles[1] == OVERVIEW_TITLE
    assert markdown_titles[2:] == list(SECTION_TITLES)


def test_guide_is_first_cell_followed_by_settings_code_cell() -> None:
    (guide_type, guide_source), (settings_type, settings_source) = read_all_cells()[:2]

    assert (guide_type, settings_type) == ("markdown", "code")
    assert guide_source.startswith(GUIDE_TITLE_PREFIX)
    assert "REPO_BRANCH = " in settings_source
    assert "RUN_SETTINGS = {" in settings_source


def test_guide_lists_defaults_matching_settings_cell() -> None:
    guide_source = read_all_cells()[0][1]
    settings = build_stage_settings("smoke")
    cell_namespace = execute_settings_cell("smoke")

    assert [text for text in GUIDE_DEFAULT_TEXTS if text not in guide_source] == []
    assert settings.optimizer == "adamw_8bit"
    assert (settings.micro_batch_size, settings.gradient_accumulation_steps) == (2, 8)
    assert (settings.lora_rank, settings.lora_alpha) == (64, 64)
    assert settings.learning_rate == 1e-4
    assert settings.long_sample_min_tokens == 3687
    assert settings.max_total_tokens == 4096
    assert settings.comparison_steps == 25
    assert settings.comparison_optimizers == ("adamw_8bit", "adamw_torch")
    assert settings.report_to == "none"
    assert cell_namespace["RUN_OPTIMIZER_COMPARISON"] is False


def test_guide_bullets_cover_exactly_the_settings_cell_names() -> None:
    guide_names = list_guide_bullet_names()
    cell_namespace = execute_settings_cell("smoke")
    run_settings_keys = read_run_settings_keys()

    unknown_names = {
        name
        for name in guide_names
        if name not in run_settings_keys and name not in cell_namespace
    }
    assert unknown_names == set()
    assert run_settings_keys - guide_names == set()


def test_comparison_cell_uses_nf4_wrapper_and_table_rows() -> None:
    comparison_cell = read_code_cell_containing("run_nf4_optimizer_comparison(")

    assert comparison_cell.startswith("if RUN_OPTIMIZER_COMPARISON:")
    assert "build_comparison_table_rows(" in comparison_cell
    assert '"skipped": "RUN_OPTIMIZER_COMPARISON = False"' in comparison_cell


def test_smoke_stage_settings_use_two_by_eight_profile_with_checkpoint_stop() -> None:
    settings = build_stage_settings("smoke")

    assert settings.training_stage == "smoke"
    assert (settings.micro_batch_size, settings.gradient_accumulation_steps) == (2, 8)
    assert (settings.lora_rank, settings.lora_alpha) == (64, 64)
    assert settings.dataset_type == "raw_test"
    assert (settings.total_steps, settings.save_steps) == (3, 2)
    assert settings.stop_after_checkpoint_step == 2
    assert settings.hub_branch == "smoke-test-4bit"
    assert settings.run_name_prefix == "LJS"


def test_final_stage_settings_train_curated_data_without_checkpoint_stop() -> None:
    settings = build_stage_settings("final")

    assert settings.training_stage == "final"
    assert (settings.micro_batch_size, settings.gradient_accumulation_steps) == (2, 8)
    assert settings.dataset_type == "curated"
    assert settings.dataset_path.endswith("/data/curated.jsonl")
    assert (settings.total_steps, settings.save_steps) == (500, 50)
    assert settings.stop_after_checkpoint_step is None
    assert settings.hub_branch is None


@pytest.mark.parametrize("wrapper_call", NF4_WRAPPER_CALLS)
def test_notebook_calls_nf4_wrapper_once(wrapper_call: str) -> None:
    read_code_cell_containing(wrapper_call)


def test_notebook_does_not_call_8bit_functions_directly() -> None:
    python_cells = [
        source for source in read_cells("code") if not source.startswith(MAGIC_PREFIX)
    ]
    call_names = {
        node.func.id
        for node in ast.walk(ast.parse("\n".join(python_cells)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }

    assert not {call.removesuffix("(") for call in EIGHT_BIT_CALLS} & call_names


def test_import_cell_names_exist_in_their_modules() -> None:
    import_tree = ast.parse(read_code_cell_containing(SETTINGS_BUILD_LINE))
    missing_names = [
        f"{statement.module}.{alias.name}"
        for statement in import_tree.body
        if isinstance(statement, ast.ImportFrom) and statement.module
        for alias in statement.names
        if alias.name not in list_module_names(statement.module)
    ]

    assert missing_names == []
