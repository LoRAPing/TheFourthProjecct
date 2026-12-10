import shutil
import subprocess
from pathlib import Path

import pytest

from kant4.finetune.evaluate.code_version import read_git_commit

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def test_read_git_commit_returns_head_sha_of_repository() -> None:
    commit_sha = read_git_commit(REPOSITORY_ROOT)
    assert commit_sha is not None
    assert len(commit_sha) == 40


def test_read_git_commit_returns_none_outside_repository(tmp_path: Path) -> None:
    assert read_git_commit(tmp_path) is None


def test_read_git_commit_returns_none_without_git(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def find_nothing(command: str) -> None:
        return None

    monkeypatch.setattr(shutil, "which", find_nothing)
    assert read_git_commit(REPOSITORY_ROOT) is None


def test_read_git_commit_returns_none_on_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_timeout(*arguments: object, **options: object) -> None:
        raise subprocess.TimeoutExpired("git", 1)

    monkeypatch.setattr(subprocess, "run", raise_timeout)
    assert read_git_commit(REPOSITORY_ROOT) is None
