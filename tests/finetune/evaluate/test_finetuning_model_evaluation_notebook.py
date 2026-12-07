import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from kant4.finetune.evaluate.eval_settings import EvalRunSettings

SOURCE_ROOT = Path(__file__).resolve().parents[3] / "src" / "kant4" / "finetune"
NOTEBOOK_PATH = SOURCE_ROOT / "evaluate" / "finetuning_model_evaluation.ipynb"
LORA_NOTEBOOK_PATH = SOURCE_ROOT / "train" / "lora_sft.ipynb"
EXPECTED_SECTION_TITLES = [
    "## 1. 설정",
    "## 2. 설치",
    "## 3. 저장소 준비",
    "## 4. import",
    "## 5. 평가 준비 (GPU 불필요)",
    "## 6. dev 답변 생성 (GPU)",
    "## 7. 출력 검사와 채점 (GPU 불필요)",
    "## 8. 집계와 저장",
]
PACKAGE_SPEC_PATTERN = re.compile(r'"([^"]+)"')
COLAB_FORM_COMMENT_PREFIX = "# @param"
DRIVE_PATH = "/content/drive/MyDrive/TheFourthProjecct/finetune_runs/run"
SAMPLE_REPO_BRANCH = "feat/finetuning-model-devaluation"


def read_notebook(path: Path) -> dict[str, list[dict[str, object]]]:
    notebook: dict[str, list[dict[str, object]]] = json.loads(
        path.read_text(encoding="utf-8")
    )
    return notebook


def read_cell_sources(path: Path, cell_type: str) -> list[str]:
    sources: list[str] = []
    for cell in read_notebook(path)["cells"]:
        source_lines = cell["source"]
        assert isinstance(source_lines, list)
        if cell["cell_type"] == cell_type:
            sources.append("".join(str(line) for line in source_lines))
    return sources


def read_code_cell_containing(path: Path, marker: str) -> str:
    matching_sources = [
        source for source in read_cell_sources(path, "code") if marker in source
    ]
    assert len(matching_sources) == 1, marker
    return matching_sources[0]


def list_package_specs(install_cell: str) -> list[str]:
    return PACKAGE_SPEC_PATTERN.findall(install_cell)


def test_notebook_has_title_and_sections_in_order() -> None:
    markdown_sources = read_cell_sources(NOTEBOOK_PATH, "markdown")
    section_titles = [
        source.splitlines()[0]
        for source in markdown_sources
        if source.startswith("## ")
    ]
    assert markdown_sources[0].startswith("# ")
    assert "결과 위치" in markdown_sources[0]
    assert section_titles == EXPECTED_SECTION_TITLES


def test_notebook_metadata_matches_training_notebook() -> None:
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    lora_notebook = json.loads(LORA_NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert notebook["metadata"] == lora_notebook["metadata"]


def test_install_cell_pins_same_versions_as_training_notebook() -> None:
    eval_specs = list_package_specs(read_code_cell_containing(NOTEBOOK_PATH, "%pip"))
    lora_specs = list_package_specs(
        read_code_cell_containing(LORA_NOTEBOOK_PATH, "%pip")
    )
    assert eval_specs[: len(lora_specs)] == lora_specs
    assert any(spec.startswith("httpx") for spec in eval_specs)


def test_settings_cell_builds_eval_settings_with_secret_name_only() -> None:
    settings_cell = read_code_cell_containing(NOTEBOOK_PATH, "EVAL_SETTINGS = {")
    cell_namespace: dict[str, object] = {}
    exec(settings_cell, cell_namespace)
    eval_settings = cell_namespace["EVAL_SETTINGS"]
    assert isinstance(eval_settings, dict)
    settings = EvalRunSettings(**eval_settings)
    assert settings.eval_dirname == "evaluation/dev"
    assert settings.max_eval_rows is None
    assert settings.judge_temperature is None
    assert settings.judge_api_key_secret_name == "OPENAI_API_KEY"
    repo_dir = cell_namespace["REPO_DIR"]
    assert isinstance(repo_dir, str)
    dev_relative_path = Path(settings.dev_path).relative_to(repo_dir)
    assert dev_relative_path == Path("data/finetune/evaluate/dataset/dev.jsonl")
    assert (SOURCE_ROOT.parents[2] / dev_relative_path).is_file()
    assert "REPO_BRANCH" in cell_namespace


def test_import_cells_import_unsloth_before_evaluate_modules() -> None:
    code_sources = read_cell_sources(NOTEBOOK_PATH, "code")
    unsloth_index = code_sources.index("import unsloth")
    evaluate_index = next(
        index
        for index, source in enumerate(code_sources)
        if "kant4.finetune.evaluate" in source
    )
    assert unsloth_index < evaluate_index


def test_code_cells_define_no_functions_or_classes() -> None:
    for source in read_cell_sources(NOTEBOOK_PATH, "code"):
        if source.startswith("%pip"):
            continue
        tree = ast.parse(source)
        assert not [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
        ]


def test_code_cells_have_no_comments_except_colab_form() -> None:
    comment_lines = [
        line.strip()
        for source in read_cell_sources(NOTEBOOK_PATH, "code")
        for line in source.splitlines()
        if line.strip().startswith("#")
    ]
    assert all(line.startswith(COLAB_FORM_COMMENT_PREFIX) for line in comment_lines)


def test_judging_cell_reads_generations_from_files_only() -> None:
    judging_cell = read_code_cell_containing(NOTEBOOK_PATH, "judge_all_targets(")
    assert "generation_reports" not in judging_cell
    assert "userdata.get(eval_settings.judge_api_key_secret_name)" in judging_cell


class DriveRecorder:
    def __init__(self) -> None:
        self.mounted_paths: list[str] = []

    def mount(self, mount_path: str) -> None:
        self.mounted_paths.append(mount_path)


class GitRecorder:
    def __init__(self, current_branch: str, pull_returncode: int = 0) -> None:
        self.current_branch = current_branch
        self.pull_returncode = pull_returncode
        self.commands: list[list[str]] = []

    def run(
        self, command: list[str], **run_options: object
    ) -> subprocess.CompletedProcess[str]:
        self.commands.append(command)
        if "rev-parse" in command:
            return subprocess.CompletedProcess(command, 0, f"{self.current_branch}\n")
        if "pull" in command:
            return subprocess.CompletedProcess(
                command, self.pull_returncode, "", "fatal: Not possible to fast-forward"
            )
        return subprocess.CompletedProcess(command, 0, "", "")

    def list_git_actions(self) -> list[str]:
        return [
            command[3] if command[1] == "-C" else command[1]
            for command in self.commands
        ]


def run_repo_cell(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    run_dir: str,
    git_recorder: GitRecorder | None = None,
) -> DriveRecorder:
    drive_recorder = DriveRecorder()
    colab_module = ModuleType("google.colab")
    colab_module.__dict__["drive"] = drive_recorder
    google_module = ModuleType("google")
    google_module.__dict__["colab"] = colab_module
    monkeypatch.setitem(sys.modules, "google", google_module)
    monkeypatch.setitem(sys.modules, "google.colab", colab_module)
    monkeypatch.setattr(sys, "path", list(sys.path))
    recorder = git_recorder or GitRecorder(SAMPLE_REPO_BRANCH)
    monkeypatch.setattr(subprocess, "run", recorder.run)
    cell_namespace: dict[str, object] = {
        "REPO_DIR": str(tmp_path),
        "REPO_URL": "unused",
        "REPO_BRANCH": SAMPLE_REPO_BRANCH,
        "EVAL_SETTINGS": {"dev_path": "dev.jsonl", "run_dirs": (run_dir,)},
    }
    exec(read_code_cell_containing(NOTEBOOK_PATH, "git clone"), cell_namespace)
    return drive_recorder


def test_repo_cell_mounts_drive_when_list_setting_is_on_drive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    drive_recorder = run_repo_cell(monkeypatch, tmp_path, DRIVE_PATH)
    assert drive_recorder.mounted_paths == ["/content/drive"]


def test_repo_cell_skips_drive_when_no_setting_is_on_drive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    drive_recorder = run_repo_cell(monkeypatch, tmp_path, str(tmp_path / "run"))
    assert drive_recorder.mounted_paths == []


def test_repo_cell_pulls_existing_repo_on_same_branch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    git_recorder = GitRecorder(SAMPLE_REPO_BRANCH)
    run_repo_cell(monkeypatch, tmp_path, DRIVE_PATH, git_recorder)
    assert git_recorder.list_git_actions() == ["rev-parse", "pull"]
    assert git_recorder.commands[-1] == [
        "git",
        "-C",
        str(tmp_path),
        "pull",
        "--ff-only",
    ]
    assert f"{tmp_path}/src" in sys.path


def test_repo_cell_stops_before_import_when_existing_repo_branch_differs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    git_recorder = GitRecorder("develop")
    with pytest.raises(RuntimeError, match="런타임 연결 해제 및 삭제") as raised:
        run_repo_cell(monkeypatch, tmp_path, DRIVE_PATH, git_recorder)
    assert "'develop'" in str(raised.value)
    assert git_recorder.list_git_actions() == ["rev-parse"]
    assert f"{tmp_path}/src" not in sys.path


def test_repo_cell_stops_when_existing_repo_cannot_fast_forward(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    git_recorder = GitRecorder(SAMPLE_REPO_BRANCH, pull_returncode=1)
    with pytest.raises(RuntimeError, match="git pull --ff-only 실패"):
        run_repo_cell(monkeypatch, tmp_path, DRIVE_PATH, git_recorder)
    assert f"{tmp_path}/src" not in sys.path


def test_repo_cell_clones_branch_when_repo_dir_is_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    git_recorder = GitRecorder(SAMPLE_REPO_BRANCH)
    run_repo_cell(monkeypatch, tmp_path / "missing", DRIVE_PATH, git_recorder)
    assert git_recorder.list_git_actions() == ["clone"]
    assert SAMPLE_REPO_BRANCH in git_recorder.commands[0]
