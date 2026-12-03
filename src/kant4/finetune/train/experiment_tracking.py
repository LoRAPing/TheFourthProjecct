"""	Colab Secret에서 W&B 키를 읽고 실험을 시작·종료.
연동 실패 처리와 W&B 관련 예외도 여기에 있음."""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, TypedDict

from .hub_publishing import redact_secret
from .jsonl_source import JsonValue
from .manifests import CheckStatus
from .sft_training import summarize_exception

WANDB_KEY_READ_ACTION = "wandb_api_key_read"
WANDB_START_ACTION = "wandb_init"
WANDB_FINISH_ACTION = "wandb_finish"
SUCCESS_EXIT_CODE = 0
FAILURE_EXIT_CODE = 1

logger = logging.getLogger(__name__)


class WandbRunStartError(Exception):
    pass


class WandbRunFinishError(Exception):
    pass


class WandbApiKeyReadError(Exception):
    pass


class WandbSummary(Protocol):
    def update(self, values: dict[str, JsonValue]) -> None: ...


class WandbRun(Protocol):
    @property
    def summary(self) -> WandbSummary: ...

    def finish(self, exit_code: int | None = None) -> None: ...


@dataclass(frozen=True)
class WandbRunTarget:
    project: str
    group: str
    name: str
    config: Mapping[str, JsonValue]


class WandbRunRecord(TypedDict):
    status: CheckStatus
    project: str | None
    group: str | None
    run_name: str | None
    failed_action: str | None
    error_summary: str | None


def read_wandb_api_key(secret_name: str) -> str:
    try:
        from google.colab import userdata

        api_key = userdata.get(secret_name)
    except Exception as error:
        raise WandbApiKeyReadError(
            f"Colab Secrets 의 {secret_name} 을 읽지 못했다({type(error).__name__}). "
            "왼쪽 보안 비밀(열쇠) 패널에서 값과 노트북 접근 허용을 확인한다."
        ) from error
    if not isinstance(api_key, str) or not api_key.strip():
        raise WandbApiKeyReadError(
            f"Colab Secrets 의 {secret_name} 값이 비어 있다. "
            "왼쪽 보안 비밀(열쇠) 패널에서 WandB API 키와 노트북 접근 허용을 확인한다."
        )
    return api_key.strip()


def read_wandb_api_key_or_none(secret_name: str) -> str | None:
    try:
        return read_wandb_api_key(secret_name)
    except WandbApiKeyReadError as error:
        logger.warning(
            "WandB 기록 없이 학습을 이어간다 action=%s error=%s",
            WANDB_KEY_READ_ACTION,
            type(error).__name__,
        )
        return None


def start_wandb_run(
    target: WandbRunTarget, api_key: str, timeout_seconds: float
) -> WandbRun:
    import wandb

    try:
        started_run: WandbRun = wandb.init(
            project=target.project,
            group=target.group,
            name=target.name,
            config=dict(target.config),
            settings=wandb.Settings(
                api_key=api_key,
                init_timeout=timeout_seconds,
                finish_timeout=timeout_seconds,
                finish_timeout_raises=True,
            ),
        )
    except Exception as error:
        raise WandbRunStartError(
            redact_secret(summarize_exception(error), api_key)
        ) from error
    return started_run


def finish_wandb_run(
    run: WandbRun, summary: Mapping[str, JsonValue], succeeded: bool, api_key: str
) -> None:
    try:
        run.summary.update(dict(summary))
        run.finish(exit_code=SUCCESS_EXIT_CODE if succeeded else FAILURE_EXIT_CODE)
    except Exception as error:
        raise WandbRunFinishError(
            redact_secret(summarize_exception(error), api_key)
        ) from error


def build_wandb_record(
    target: WandbRunTarget | None, status: CheckStatus
) -> WandbRunRecord:
    return WandbRunRecord(
        status=status,
        project=None if target is None else target.project,
        group=None if target is None else target.group,
        run_name=None if target is None else target.name,
        failed_action=None,
        error_summary=None,
    )


def record_wandb_failure(
    record: WandbRunRecord, action: str, error: Exception
) -> WandbRunRecord:
    logger.warning(
        "WandB 기록 없이 학습을 이어간다 action=%s error=%s",
        action,
        type(error).__name__,
    )
    return {
        **record,
        "status": "failed",
        "failed_action": action,
        "error_summary": str(error),
    }
