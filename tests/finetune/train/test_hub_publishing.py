from pathlib import Path

import huggingface_hub
import pytest
from huggingface_hub import get_session
from huggingface_hub.utils._http import default_client_factory

from kant4.finetune.train import hub_publishing
from kant4.finetune.train.hub_publishing import (
    FINAL_MODEL_UPLOAD_PATTERNS,
    HubTargetReport,
    configure_hub_timeout,
    download_model_snapshot,
    find_missing_final_model_files,
    read_hub_token,
    redact_secret,
    upload_folder_as_one_commit,
    verify_private_repo_branch,
)
from tests.finetune.train.fakes import (
    FakeBranch,
    FakeCommit,
    FakeRepoInfo,
    FakeRepoRefs,
)

COMMIT_SHA = "f" * 40


class FakeHubApi:
    def __init__(
        self,
        private: bool = True,
        branches: tuple[str, ...] = ("main",),
        commit_oid: str = COMMIT_SHA,
    ) -> None:
        self.private = private
        self.branches = branches
        self.commit_oid = commit_oid
        self.created_branches: list[tuple[str, bool]] = []
        self.upload_arguments: dict[str, object] | None = None

    def repo_info(self, repo_id: str) -> FakeRepoInfo:
        return FakeRepoInfo(private=self.private)

    def list_repo_refs(self, repo_id: str) -> FakeRepoRefs:
        return FakeRepoRefs(branches=[FakeBranch(name=name) for name in self.branches])

    def create_branch(self, repo_id: str, *, branch: str, exist_ok: bool) -> None:
        self.created_branches.append((branch, exist_ok))

    def upload_folder(self, **upload_arguments: object) -> FakeCommit:
        self.upload_arguments = upload_arguments
        return FakeCommit(oid=self.commit_oid)


@pytest.fixture
def final_model_dir(tmp_path: Path) -> Path:
    for filename in (
        "adapter_model.safetensors",
        "adapter_config.json",
        "tokenizer_config.json",
    ):
        (tmp_path / filename).write_text("{}", encoding="utf-8")
    return tmp_path


def test_read_hub_token_reads_colab_secret_and_hides_value_on_error(
    fake_colab_secrets: dict[str, str],
) -> None:
    fake_colab_secrets["HF_TOKEN"] = " hf_value \n"
    fake_colab_secrets["EMPTY"] = "   "

    assert read_hub_token("HF_TOKEN") == "hf_value"
    with pytest.raises(ValueError, match="EMPTY 값이 비어 있다"):
        read_hub_token("EMPTY")


def test_redact_secret_masks_every_occurrence() -> None:
    assert redact_secret("token hf_x in hf_x", "hf_x") == "token *** in ***"
    assert redact_secret("no secret", "") == "no secret"


def test_configure_hub_timeout_sets_timeout_on_shared_client() -> None:
    try:
        configure_hub_timeout(12.5)
        hub_timeout = get_session().timeout
    finally:
        huggingface_hub.set_client_factory(default_client_factory)

    assert (hub_timeout.connect, hub_timeout.read) == (12.5, 12.5)
    assert get_session().timeout.read is None


def test_verify_private_repo_branch_refuses_public_repository() -> None:
    with pytest.raises(ValueError, match="비공개 저장소가 아니다"):
        verify_private_repo_branch(FakeHubApi(private=False), "team/model", "smoke")


def test_verify_private_repo_branch_creates_only_missing_branch() -> None:
    existing_api = FakeHubApi(branches=("main", "smoke"))
    missing_api = FakeHubApi()

    existing_report = verify_private_repo_branch(existing_api, "team/model", "smoke")
    missing_report = verify_private_repo_branch(missing_api, "team/model", "smoke")

    assert (existing_report.branch_created, existing_api.created_branches) == (
        False,
        [],
    )
    assert (missing_report.branch_created, missing_api.created_branches) == (
        True,
        [("smoke", True)],
    )


UPLOAD_TARGET = HubTargetReport(
    repo_id="team/model", branch="smoke", branch_created=False
)


def test_upload_folder_as_one_commit_uploads_allowed_files_in_one_call(
    final_model_dir: Path,
) -> None:
    hub_api = FakeHubApi()

    commit_sha = upload_folder_as_one_commit(
        hub_api,
        UPLOAD_TARGET,
        final_model_dir,
        (*FINAL_MODEL_UPLOAD_PATTERNS, "run_manifest.json"),
        "smoke run",
    )

    assert commit_sha == COMMIT_SHA
    assert hub_api.upload_arguments == {
        "repo_id": "team/model",
        "folder_path": str(final_model_dir),
        "revision": "smoke",
        "commit_message": "smoke run",
        "allow_patterns": [*FINAL_MODEL_UPLOAD_PATTERNS, "run_manifest.json"],
    }


def test_upload_folder_as_one_commit_rejects_bad_commit_sha(
    final_model_dir: Path,
) -> None:
    with pytest.raises(ValueError, match="40자리"):
        upload_folder_as_one_commit(
            FakeHubApi(commit_oid="abc"),
            UPLOAD_TARGET,
            final_model_dir,
            FINAL_MODEL_UPLOAD_PATTERNS,
            "m",
        )


def test_find_missing_final_model_files_lists_required_files(tmp_path: Path) -> None:
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")

    assert find_missing_final_model_files(tmp_path) == [
        "adapter_model.safetensors",
        "tokenizer_config.json",
    ]


def test_download_model_snapshot_pins_commit_and_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    download_arguments: dict[str, object] = {}

    def record_snapshot_download(**arguments: object) -> str:
        download_arguments.update(arguments)
        return str(tmp_path)

    monkeypatch.setattr(hub_publishing, "snapshot_download", record_snapshot_download)

    downloaded_dir = download_model_snapshot(
        "team/model", COMMIT_SHA, "hf_x", tmp_path, 30.0
    )

    assert downloaded_dir == str(tmp_path)
    assert download_arguments == {
        "repo_id": "team/model",
        "revision": COMMIT_SHA,
        "local_dir": str(tmp_path),
        "token": "hf_x",
        "etag_timeout": 30.0,
    }
