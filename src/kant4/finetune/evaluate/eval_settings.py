from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from pydantic import SecretStr

from kant4.finetune.evaluate.judge_settings import (
    DEFAULT_JUDGE_MAX_NEW_TOKENS,
    JudgeRunSettings,
)
from kant4.util import ModelEndpointSettings, TransportKind

DEFAULT_EVAL_DIRNAME = "evaluation/dev"
DEFAULT_JUDGE_TIMEOUT_SECONDS = 120.0
DEFAULT_JUDGE_MAX_CONCURRENCY = 4
PARENT_DIRECTORY_PART = ".."


@dataclass(frozen=True, kw_only=True)
class DevEvalCommonSettings:
    dev_path: str
    field_mapping: Mapping[str, str] = field(default_factory=dict[str, str])
    judge_transport: str = TransportKind.OPENAI.value
    judge_base_url: str | None = None
    judge_model_name: str = ""
    judge_timeout_seconds: float = DEFAULT_JUDGE_TIMEOUT_SECONDS
    judge_max_new_tokens: int = DEFAULT_JUDGE_MAX_NEW_TOKENS
    judge_temperature: float | None = None
    judge_api_key_secret_name: str = "OPENAI_API_KEY"
    judge_max_concurrency: int = DEFAULT_JUDGE_MAX_CONCURRENCY
    eval_dirname: str = DEFAULT_EVAL_DIRNAME
    max_eval_rows: int | None = None

    def __post_init__(self) -> None:
        if self.max_eval_rows is not None and self.max_eval_rows < 1:
            raise ValueError(
                f"max_eval_rows 는 None 또는 1 이상이어야 한다: {self.max_eval_rows}"
            )
        if self.judge_max_concurrency < 1:
            raise ValueError(
                "judge_max_concurrency 는 1 이상이어야 한다: "
                f"{self.judge_max_concurrency}"
            )
        self._reject_unsafe_eval_dirname()

    def _reject_unsafe_eval_dirname(self) -> None:
        dirname_path = PurePosixPath(self.eval_dirname)
        if (
            not self.eval_dirname.strip()
            or dirname_path.is_absolute()
            or PARENT_DIRECTORY_PART in dirname_path.parts
        ):
            raise ValueError(
                "eval_dirname 은 실행 폴더 아래 상대 경로여야 한다"
                f"(절대 경로·'..' 금지): {self.eval_dirname!r}"
            )


@dataclass(frozen=True, kw_only=True)
class EvalRunSettings(DevEvalCommonSettings):
    run_dirs: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.run_dirs:
            raise ValueError("run_dirs 에 평가할 실행 폴더를 하나 이상 적는다")
        super().__post_init__()


def build_judge_run_settings(
    settings: DevEvalCommonSettings, api_key: SecretStr | None
) -> JudgeRunSettings:
    if not settings.judge_model_name.strip():
        raise ValueError(
            "judge_model_name 이 비어 있다. 1번 설정 셀에 채점 모델 id 를 적는다."
        )
    return JudgeRunSettings(
        endpoint=ModelEndpointSettings(
            transport=TransportKind(settings.judge_transport),
            base_url=settings.judge_base_url,
            model_name=settings.judge_model_name,
            timeout_seconds=settings.judge_timeout_seconds,
            api_token=api_key,
        ),
        max_new_tokens=settings.judge_max_new_tokens,
        temperature=settings.judge_temperature,
    )
