import ast
import json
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
)
EIGHT_BIT_CALLS = (
    "run_profile_attempt(",
    "resume_run(",
    "verify_local_reload(",
    "verify_hub_reload(",
)
MAGIC_PREFIX = "%"
COMPARISON_MARKERS = ("run_optimizer_comparison", "RUN_OPTIMIZER_COMPARISON")
SECTION_TITLES = (
    "## 1. 설정",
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


def build_stage_settings(training_stage: str) -> SftRunSettings:
    settings_cell = read_code_cell_containing("RUN_SETTINGS = {").replace(
        'TRAINING_STAGE = "smoke"', f"TRAINING_STAGE = {training_stage!r}"
    )
    cell_namespace: dict[str, object] = {"SftRunSettings": SftRunSettings}
    exec(settings_cell, cell_namespace)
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


def test_notebook_keeps_sections_one_to_fourteen_without_comparison_cell() -> None:
    markdown_titles = [source.splitlines()[0] for source in read_cells("markdown")]
    notebook_text = NOTEBOOK_PATH.read_text(encoding="utf-8")

    assert markdown_titles[1:] == list(SECTION_TITLES)
    assert not [marker for marker in COMPARISON_MARKERS if marker in notebook_text]
    assert "## 15." not in notebook_text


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
