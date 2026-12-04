import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from huggingface_hub import set_client_factory, snapshot_download
from huggingface_hub.utils._http import default_client_factory

COMMIT_SHA_PATTERN = re.compile(r"[0-9a-f]{40}")
REDACTED_SECRET = "***"
FINAL_MODEL_UPLOAD_PATTERNS = (
    "adapter_model.safetensors",
    "adapter_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
)
REQUIRED_FINAL_MODEL_FILES = (
    "adapter_model.safetensors",
    "adapter_config.json",
    "tokenizer_config.json",
)


class TimeoutSettableClient(Protocol):
    @property
    def timeout(self) -> object: ...

    @timeout.setter
    def timeout(self, timeout: float) -> None: ...


class RepoVisibility(Protocol):
    @property
    def private(self) -> bool | None: ...


class BranchReference(Protocol):
    @property
    def name(self) -> str: ...


class RepoReferences(Protocol):
    @property
    def branches(self) -> Sequence[BranchReference]: ...


class UploadedCommit(Protocol):
    @property
    def oid(self) -> str: ...


class HubApi(Protocol):
    def repo_info(self, repo_id: str) -> RepoVisibility: ...

    def list_repo_refs(self, repo_id: str) -> RepoReferences: ...

    def create_branch(self, repo_id: str, *, branch: str, exist_ok: bool) -> None: ...

    def upload_folder(
        self,
        *,
        repo_id: str,
        folder_path: str,
        revision: str,
        commit_message: str,
        allow_patterns: list[str],
    ) -> UploadedCommit: ...


@dataclass(frozen=True)
class HubTargetReport:
    repo_id: str
    branch: str
    branch_created: bool


def read_hub_token(secret_name: str) -> str:
    from google.colab import userdata

    hub_token = userdata.get(secret_name)
    if not isinstance(hub_token, str) or not hub_token.strip():
        raise ValueError(
            f"Colab Secrets 의 {secret_name} 값이 비어 있다. "
            "왼쪽 보안 비밀(열쇠) 패널에서 값과 노트북 접근 허용을 확인한다."
        )
    return hub_token.strip()


def redact_secret(text: str, secret: str) -> str:
    return text.replace(secret, REDACTED_SECRET) if secret else text


def _apply_hub_client_timeout[HubClient: TimeoutSettableClient](
    hub_client: HubClient, timeout_seconds: float
) -> HubClient:
    hub_client.timeout = timeout_seconds
    return hub_client


def configure_hub_timeout(timeout_seconds: float) -> None:
    set_client_factory(
        lambda: _apply_hub_client_timeout(default_client_factory(), timeout_seconds)
    )


def verify_private_repo_branch(
    api: HubApi, repo_id: str, branch: str
) -> HubTargetReport:
    if api.repo_info(repo_id).private is not True:
        raise ValueError(
            f"{repo_id} 는 비공개 저장소가 아니다. 업로드를 중단한다. "
            "Hub 저장소 설정에서 공개 범위를 확인하거나 settings.hub_repo_id 를 바꾼다."
        )
    existing_branches = {
        reference.name for reference in api.list_repo_refs(repo_id).branches
    }
    branch_created = branch not in existing_branches
    if branch_created:
        api.create_branch(repo_id, branch=branch, exist_ok=True)
    return HubTargetReport(
        repo_id=repo_id, branch=branch, branch_created=branch_created
    )


def find_missing_final_model_files(final_dir: str | Path) -> list[str]:
    return [
        required_filename
        for required_filename in REQUIRED_FINAL_MODEL_FILES
        if not (Path(final_dir) / required_filename).is_file()
    ]


def upload_final_model(
    api: HubApi, repo_id: str, branch: str, final_dir: str | Path, commit_message: str
) -> str:
    missing_files = find_missing_final_model_files(final_dir)
    if missing_files:
        raise FileNotFoundError(f"{final_dir} 에 업로드할 파일이 없다: {missing_files}")
    uploaded_commit = api.upload_folder(
        repo_id=repo_id,
        folder_path=str(final_dir),
        revision=branch,
        commit_message=commit_message,
        allow_patterns=list(FINAL_MODEL_UPLOAD_PATTERNS),
    )
    if not COMMIT_SHA_PATTERN.fullmatch(uploaded_commit.oid):
        raise ValueError(
            f"Hub 가 돌려준 커밋 SHA 가 40자리 16진수가 아니다: {uploaded_commit.oid!r}"
        )
    return uploaded_commit.oid


def download_model_snapshot(
    repo_id: str,
    commit_sha: str,
    token: str,
    local_dir: str | Path,
    timeout_seconds: float,
) -> str:
    downloaded_dir: str = snapshot_download(
        repo_id=repo_id,
        revision=commit_sha,
        local_dir=str(local_dir),
        token=token,
        etag_timeout=timeout_seconds,
    )
    return downloaded_dir
