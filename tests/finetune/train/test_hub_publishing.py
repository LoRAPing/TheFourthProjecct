import sys
from types import ModuleType, SimpleNamespace

import pytest

huggingface_hub = pytest.importorskip("huggingface_hub")

from huggingface_hub.utils import get_session
from huggingface_hub.utils._http import default_client_factory

from kant4.finetune.train import hub_publishing
from kant4.finetune.train.hub_publishing import (
    FINAL_MODEL_UPLOAD_PATTERNS,
    configure_hub_timeout,
    download_model_snapshot,
    find_missing_final_model_files,
    read_hub_token,
    redact_secret,
    upload_final_model,
    verify_private_repo_branch,
)

COMMIT_SHA = "f" * 40


class FakeHubApi:
    def __init__(self, private=True, branches=("main",), commit_oid=COMMIT_SHA):
        self.private = private
        self.branches = branches
        self.commit_oid = commit_oid
        self.created_branches = []
        self.upload_arguments = None

    def repo_info(self, repo_id):
        return SimpleNamespace(private=self.private)

    def list_repo_refs(self, repo_id):
        return SimpleNamespace(
            branches=[SimpleNamespace(name=name) for name in self.branches]
        )

    def create_branch(self, repo_id, *, branch, exist_ok):
        self.created_branches.append((branch, exist_ok))

    def upload_folder(self, **upload_arguments):
        self.upload_arguments = upload_arguments
        return SimpleNamespace(oid=self.commit_oid)


@pytest.fixture
def fake_colab_secrets(monkeypatch):
    secrets = {}
    google_module = ModuleType("google")
    colab_module = ModuleType("google.colab")
    colab_module.userdata = SimpleNamespace(get=secrets.get)
    google_module.colab = colab_module
    monkeypatch.setitem(sys.modules, "google", google_module)
    monkeypatch.setitem(sys.modules, "google.colab", colab_module)
    return secrets


@pytest.fixture
def final_model_dir(tmp_path):
    for filename in (
        "adapter_model.safetensors",
        "adapter_config.json",
        "tokenizer_config.json",
    ):
        (tmp_path / filename).write_text("{}", encoding="utf-8")
    return tmp_path


def test_read_hub_token_reads_colab_secret_and_hides_value_on_error(fake_colab_secrets):
    fake_colab_secrets["HF_TOKEN"] = " hf_value \n"
    fake_colab_secrets["EMPTY"] = "   "

    assert read_hub_token("HF_TOKEN") == "hf_value"
    with pytest.raises(ValueError, match="EMPTY 값이 비어 있다"):
        read_hub_token("EMPTY")


def test_redact_secret_masks_every_occurrence():
    assert redact_secret("token hf_x in hf_x", "hf_x") == "token *** in ***"
    assert redact_secret("no secret", "") == "no secret"


def test_configure_hub_timeout_sets_timeout_on_shared_client():
    try:
        configure_hub_timeout(12.5)
        hub_timeout = get_session().timeout
    finally:
        huggingface_hub.set_client_factory(default_client_factory)

    assert (hub_timeout.connect, hub_timeout.read) == (12.5, 12.5)
    assert get_session().timeout.read is None


def test_verify_private_repo_branch_refuses_public_repository():
    with pytest.raises(ValueError, match="비공개 저장소가 아니다"):
        verify_private_repo_branch(FakeHubApi(private=False), "team/model", "smoke")


def test_verify_private_repo_branch_creates_only_missing_branch():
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


def test_upload_final_model_uploads_allowed_files_in_one_commit(final_model_dir):
    hub_api = FakeHubApi()

    commit_sha = upload_final_model(
        hub_api, "team/model", "smoke", final_model_dir, "smoke run"
    )

    assert commit_sha == COMMIT_SHA
    assert hub_api.upload_arguments == {
        "repo_id": "team/model",
        "folder_path": str(final_model_dir),
        "revision": "smoke",
        "commit_message": "smoke run",
        "allow_patterns": list(FINAL_MODEL_UPLOAD_PATTERNS),
    }


def test_upload_final_model_rejects_missing_files_and_bad_commit_sha(
    tmp_path, final_model_dir
):
    with pytest.raises(FileNotFoundError, match="adapter_model.safetensors"):
        upload_final_model(FakeHubApi(), "team/model", "smoke", tmp_path / "empty", "m")
    with pytest.raises(ValueError, match="40자리"):
        upload_final_model(
            FakeHubApi(commit_oid="abc"), "team/model", "smoke", final_model_dir, "m"
        )


def test_find_missing_final_model_files_lists_required_files(tmp_path):
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")

    assert find_missing_final_model_files(tmp_path) == [
        "adapter_model.safetensors",
        "tokenizer_config.json",
    ]


def test_download_model_snapshot_pins_commit_and_timeout(monkeypatch, tmp_path):
    download_arguments = {}
    monkeypatch.setattr(
        hub_publishing,
        "snapshot_download",
        lambda **arguments: download_arguments.update(arguments) or str(tmp_path),
    )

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
