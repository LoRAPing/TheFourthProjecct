import re
from pathlib import Path

import pytest

from kant4.app.cli.exit_codes import (
    EXIT_INVALID_INPUT,
    EXIT_PROCESSING_FAILED,
    EXIT_SUCCESS,
)
from kant4.app.cli.index_command import (
    parse_index_arguments,
    run_build_index_command,
    write_index_progress,
    write_index_summary,
)
from kant4.rag.assembly import create_indexer
from kant4.shared_model.types import IndexProgress, IngestFailure
from kant4.util import Settings
from tests.app.builders import apply_environment
from tests.model_client.builders import build_embedder
from tests.rag.builders import (
    FIXTURE_DOCUMENTS_DIR,
    FIXTURE_INDEX_NAME,
    build_manifest_for,
)

SUMMARY_PATTERN = re.compile(
    r"색인 완료: index=(?P<index>\S+) documents=(?P<documents>\d+) "
    r"chunks=(?P<chunks>\d+) failures=(?P<failures>\d+)"
)
PROGRESS_STAGES = ["parse", "chunk", "embed", "upsert"]
FIRST_FIXTURE_DOCUMENT = FIXTURE_DOCUMENTS_DIR / "가나전자_주식소각결정.md"


def read_stage_order(output: str) -> list[str]:
    stages: list[str] = []
    for stage in re.findall(r"^  \[(\w+)\] \d+/\d+$", output, flags=re.MULTILINE):
        if stage not in stages:
            stages.append(stage)
    return stages


def test_parse_index_arguments_defaults_to_no_rebuild() -> None:
    assert not parse_index_arguments([]).rebuild


def test_parse_index_arguments_reads_the_rebuild_flag() -> None:
    assert parse_index_arguments(["--rebuild"]).rebuild


def test_write_index_progress_writes_stage_and_counts(
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_index_progress(IndexProgress(stage="embed", done=2, total=5))
    assert capsys.readouterr().out == "  [embed] 2/5\n"


def test_write_index_summary_lists_counts_and_every_failure(
    capsys: pytest.CaptureFixture[str],
) -> None:
    failure = IngestFailure(doc_id="깨진문서", stage="parse", reason="읽지 못했다")
    manifest = build_manifest_for(build_embedder(), chunk_count=4).model_copy(
        update={"failures": [failure]}
    )
    write_index_summary(manifest)
    output = capsys.readouterr().out
    assert (
        f"색인 완료: index={FIXTURE_INDEX_NAME} documents=1 chunks=4 failures=1"
        in output
    )
    assert f"embedder_id={manifest.embedder_id}" in output
    assert "  ! 실패 깨진문서 [parse] 읽지 못했다" in output


def test_run_build_index_command_builds_the_index_and_prints_progress_and_summary(
    app_settings: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_build_index_command([]) == EXIT_SUCCESS
    output = capsys.readouterr().out
    assert read_stage_order(output) == PROGRESS_STAGES
    match = SUMMARY_PATTERN.search(output)
    assert match is not None
    manifest = create_indexer(app_settings).get_manifest(FIXTURE_INDEX_NAME)
    assert manifest is not None
    assert match["index"] == FIXTURE_INDEX_NAME
    assert int(match["documents"]) == manifest.document_count
    assert int(match["chunks"]) == manifest.chunk_count
    assert int(match["failures"]) == len(manifest.failures) == 0
    assert (app_settings.index.directory / f"{FIXTURE_INDEX_NAME}.json").is_file()


def test_run_build_index_command_refuses_to_overwrite_without_rebuild(
    indexed_settings: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    del indexed_settings
    capsys.readouterr()
    assert run_build_index_command([]) == EXIT_PROCESSING_FAILED
    assert "오류(ingest_failed)" in capsys.readouterr().err


def test_run_build_index_command_overwrites_with_rebuild(
    indexed_settings: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    previous_manifest = create_indexer(indexed_settings).get_manifest(
        FIXTURE_INDEX_NAME
    )
    capsys.readouterr()
    assert run_build_index_command(["--rebuild"]) == EXIT_SUCCESS
    assert SUMMARY_PATTERN.search(capsys.readouterr().out) is not None
    rebuilt_manifest = create_indexer(indexed_settings).get_manifest(FIXTURE_INDEX_NAME)
    assert previous_manifest is not None
    assert rebuilt_manifest is not None
    assert rebuilt_manifest.fingerprint == previous_manifest.fingerprint


def test_run_build_index_command_reports_documents_that_could_not_be_read(
    app_environment: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    documents_dir = tmp_path / "documents"
    documents_dir.mkdir()
    (documents_dir / FIRST_FIXTURE_DOCUMENT.name).write_bytes(
        FIRST_FIXTURE_DOCUMENT.read_bytes()
    )
    (documents_dir / "깨진문서.md").write_bytes(b"\xff\xfe\xfa\xfb")
    apply_environment(
        monkeypatch, {**app_environment, "DOCUMENTS_DIR": str(documents_dir)}
    )
    assert run_build_index_command([]) == EXIT_SUCCESS
    output = capsys.readouterr().out
    match = SUMMARY_PATTERN.search(output)
    assert match is not None
    assert int(match["failures"]) == 1
    assert "! 실패 깨진문서 [parse]" in output


def test_run_build_index_command_fails_when_documents_folder_is_missing(
    app_environment: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    apply_environment(
        monkeypatch, {**app_environment, "DOCUMENTS_DIR": str(tmp_path / "nothing")}
    )
    assert run_build_index_command([]) == EXIT_PROCESSING_FAILED
    assert "DOCUMENTS_DIR" in capsys.readouterr().err


@pytest.mark.parametrize("arguments", [["--unknown"], ["extra"], ["--rebuild=yes"]])
def test_run_build_index_command_rejects_wrong_arguments_with_exit_code_2(
    app_settings: Settings,
    arguments: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert run_build_index_command(arguments) == EXIT_INVALID_INPUT
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "usage:" in captured.err
    assert not app_settings.index.directory.exists()


def test_run_build_index_command_rejects_an_unusable_index_name_with_exit_code_2(
    app_environment: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    apply_environment(monkeypatch, {**app_environment, "INDEX_NAME": "bad name!"})
    assert run_build_index_command([]) == EXIT_INVALID_INPUT
    assert "오류(invalid_input)" in capsys.readouterr().err


def test_run_build_index_command_rejects_broken_settings_with_exit_code_2(
    app_environment: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    apply_environment(monkeypatch, {**app_environment, "EMBEDDING_DIMENSION": "zero"})
    assert run_build_index_command([]) == EXIT_INVALID_INPUT
    assert "EMBEDDING_DIMENSION" in capsys.readouterr().err
