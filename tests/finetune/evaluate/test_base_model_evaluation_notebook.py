import ast
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from kant4.finetune.evaluate.base_target import (
    DEFAULT_BASE_OUTPUT_DIR,
    BaseModelEvalSettings,
)
from tests.finetune.evaluate.test_finetuning_model_evaluation_notebook import (
    EXPECTED_SECTION_TITLES,
    LORA_NOTEBOOK_PATH,
    NOTEBOOK_PATH,
    SAMPLE_REPO_BRANCH,
    SOURCE_ROOT,
    DriveRecorder,
    GitRecorder,
    list_package_specs,
    read_cell_sources,
    read_code_cell_containing,
)

BASE_NOTEBOOK_PATH = SOURCE_ROOT / "evaluate" / "base_model_evaluation.ipynb"
SETTINGS_CELL_MARKER = "BASE_EVAL_SETTINGS = {"
COLAB_FORM_COMMENT_PREFIX = "# @param"
BASE_QUANTIZATION_GUIDE_LINES = [
    "# 평가할 기반 모델 양자화",
    '# "both": nf4(4bit)와 int8(8bit)를 차례로 평가 (기본값)',
    '# "nf4" : lora_sft.ipynb(4bit) 로 학습한 어댑터와 비교할 때',
    '# "int8": lora_sft_8bit.ipynb(8bit) 로 학습한 어댑터와 비교할 때',
]
BASE_QUANTIZATION_LINE = 'BASE_QUANTIZATION = "both"  # @param ["both", "nf4", "int8"]'
SHARED_CODE_CELL_MARKERS = (
    "%pip",
    "run_dev_generation(eval_inputs)",
    "save_evaluation_results(",
)


def run_settings_cell() -> dict[str, object]:
    cell_namespace: dict[str, object] = {}
    exec(
        read_code_cell_containing(BASE_NOTEBOOK_PATH, SETTINGS_CELL_MARKER),
        cell_namespace,
    )
    return cell_namespace


def build_settings_from_cell() -> BaseModelEvalSettings:
    base_eval_settings = run_settings_cell()["BASE_EVAL_SETTINGS"]
    assert isinstance(base_eval_settings, dict)
    return BaseModelEvalSettings(**base_eval_settings)


def read_adapter_settings_values() -> dict[str, object]:
    cell_namespace: dict[str, object] = {}
    exec(read_code_cell_containing(NOTEBOOK_PATH, "EVAL_SETTINGS = {"), cell_namespace)
    eval_settings = cell_namespace["EVAL_SETTINGS"]
    assert isinstance(eval_settings, dict)
    return eval_settings


def test_base_notebook_has_title_and_same_sections_as_adapter_notebook() -> None:
    markdown_sources = read_cell_sources(BASE_NOTEBOOK_PATH, "markdown")
    section_titles = [
        source.splitlines()[0]
        for source in markdown_sources
        if source.startswith("## ")
    ]
    assert markdown_sources[0].startswith("# ")
    assert "결과 위치" in markdown_sources[0]
    assert section_titles == EXPECTED_SECTION_TITLES


def test_base_notebook_metadata_matches_training_notebook() -> None:
    notebook = json.loads(BASE_NOTEBOOK_PATH.read_text(encoding="utf-8"))
    lora_notebook = json.loads(LORA_NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert notebook["metadata"] == lora_notebook["metadata"]


def test_base_install_cell_pins_same_versions_as_training_notebook() -> None:
    base_specs = list_package_specs(
        read_code_cell_containing(BASE_NOTEBOOK_PATH, "%pip")
    )
    lora_specs = list_package_specs(
        read_code_cell_containing(LORA_NOTEBOOK_PATH, "%pip")
    )
    assert base_specs[: len(lora_specs)] == lora_specs
    assert any(spec.startswith("httpx") for spec in base_specs)


def test_base_settings_cell_shows_quantization_choices_with_guide() -> None:
    settings_cell = read_code_cell_containing(BASE_NOTEBOOK_PATH, SETTINGS_CELL_MARKER)
    settings_lines = settings_cell.splitlines()
    guide_start = settings_lines.index(BASE_QUANTIZATION_GUIDE_LINES[0])
    guide_end = guide_start + len(BASE_QUANTIZATION_GUIDE_LINES)
    assert settings_lines[guide_start:guide_end] == BASE_QUANTIZATION_GUIDE_LINES
    assert settings_lines[guide_end] == BASE_QUANTIZATION_LINE


def test_base_settings_cell_builds_settings_with_defaults() -> None:
    cell_namespace = run_settings_cell()
    settings = build_settings_from_cell()
    assert cell_namespace["BASE_QUANTIZATION"] == "both"
    assert settings.base_quantization == "both"
    assert settings.base_output_dir == DEFAULT_BASE_OUTPUT_DIR
    assert settings.eval_dirname == "evaluation/dev"
    assert settings.max_eval_rows is None
    assert settings.judge_api_key_secret_name == "OPENAI_API_KEY"
    repo_dir = cell_namespace["REPO_DIR"]
    assert isinstance(repo_dir, str)
    dev_relative_path = Path(settings.dev_path).relative_to(repo_dir)
    assert dev_relative_path == Path("data/finetune/evaluate/dataset/dev.jsonl")
    assert "REPO_BRANCH" in cell_namespace


def test_base_settings_cell_uses_same_judge_defaults_as_adapter_notebook() -> None:
    base_values = run_settings_cell()["BASE_EVAL_SETTINGS"]
    assert isinstance(base_values, dict)
    adapter_values = read_adapter_settings_values()
    shared_keys = (adapter_values.keys() & base_values.keys()) - {"dev_path"}
    assert shared_keys == set(adapter_values) - {"dev_path", "run_dirs"}
    assert {key: base_values[key] for key in shared_keys} == {
        key: adapter_values[key] for key in shared_keys
    }


def test_base_code_cells_share_generation_and_saving_with_adapter_notebook() -> None:
    for marker in SHARED_CODE_CELL_MARKERS:
        assert read_code_cell_containing(
            BASE_NOTEBOOK_PATH, marker
        ) == read_code_cell_containing(NOTEBOOK_PATH, marker)


def test_base_preparation_cell_builds_base_inputs() -> None:
    preparation_cell = read_code_cell_containing(
        BASE_NOTEBOOK_PATH, "prepare_base_eval_inputs("
    )
    assert "eval_inputs = prepare_base_eval_inputs(base_eval_settings)" in (
        preparation_cell
    )


def test_base_import_cells_import_unsloth_before_evaluate_modules() -> None:
    code_sources = read_cell_sources(BASE_NOTEBOOK_PATH, "code")
    unsloth_index = code_sources.index("import unsloth")
    evaluate_index = next(
        index
        for index, source in enumerate(code_sources)
        if "kant4.finetune.evaluate" in source
    )
    assert unsloth_index < evaluate_index


def test_base_code_cells_define_no_functions_or_classes() -> None:
    for source in read_cell_sources(BASE_NOTEBOOK_PATH, "code"):
        if source.startswith("%pip"):
            continue
        tree = ast.parse(source)
        assert not [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
        ]


def test_base_code_cells_have_no_comments_except_colab_form_and_guide() -> None:
    comment_lines = [
        line.strip()
        for source in read_cell_sources(BASE_NOTEBOOK_PATH, "code")
        for line in source.splitlines()
        if line.strip().startswith("#")
    ]
    assert all(
        line.startswith(COLAB_FORM_COMMENT_PREFIX)
        or line in BASE_QUANTIZATION_GUIDE_LINES
        for line in comment_lines
    )


def test_base_judging_cell_reads_generations_from_files_only() -> None:
    judging_cell = read_code_cell_containing(BASE_NOTEBOOK_PATH, "judge_all_targets(")
    assert "generation_reports" not in judging_cell
    assert "userdata.get(base_eval_settings.judge_api_key_secret_name)" in (
        judging_cell
    )


def run_base_repo_cell(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, base_output_dir: str
) -> DriveRecorder:
    drive_recorder = DriveRecorder()
    colab_module = ModuleType("google.colab")
    colab_module.__dict__["drive"] = drive_recorder
    google_module = ModuleType("google")
    google_module.__dict__["colab"] = colab_module
    monkeypatch.setitem(sys.modules, "google", google_module)
    monkeypatch.setitem(sys.modules, "google.colab", colab_module)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(subprocess, "run", GitRecorder(SAMPLE_REPO_BRANCH).run)
    cell_namespace: dict[str, object] = {
        "REPO_DIR": str(tmp_path),
        "REPO_URL": "unused",
        "REPO_BRANCH": SAMPLE_REPO_BRANCH,
        "BASE_EVAL_SETTINGS": {
            "dev_path": "dev.jsonl",
            "base_output_dir": base_output_dir,
        },
    }
    exec(read_code_cell_containing(BASE_NOTEBOOK_PATH, "git clone"), cell_namespace)
    return drive_recorder


def test_base_repo_cell_mounts_drive_when_output_dir_is_on_drive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    drive_recorder = run_base_repo_cell(monkeypatch, tmp_path, DEFAULT_BASE_OUTPUT_DIR)
    assert drive_recorder.mounted_paths == ["/content/drive"]
    assert f"{tmp_path}/src" in sys.path


def test_base_repo_cell_skips_drive_when_output_dir_is_local(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    drive_recorder = run_base_repo_cell(monkeypatch, tmp_path, str(tmp_path / "base"))
    assert drive_recorder.mounted_paths == []
