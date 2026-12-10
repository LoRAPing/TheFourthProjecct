from pydantic import BaseModel, ConfigDict, Field

from kant4.model_client.factory import create_judge
from kant4.shared_model.interfaces import Judge
from kant4.shared_model.types import GenConfig
from kant4.util import ChatModelSettings, ModelEndpointSettings, Settings

DEFAULT_JUDGE_MAX_NEW_TOKENS = 8192


class JudgeRunSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    endpoint: ModelEndpointSettings
    max_new_tokens: int = Field(default=DEFAULT_JUDGE_MAX_NEW_TOKENS, ge=1)
    temperature: float | None = Field(default=None, ge=0)


def build_judge_gen_config(settings: JudgeRunSettings) -> GenConfig:
    return GenConfig(
        do_sample=settings.temperature is not None and settings.temperature > 0,
        temperature=settings.temperature,
        max_new_tokens=settings.max_new_tokens,
    )


def create_run_judge(settings: JudgeRunSettings) -> Judge:
    return create_judge(Settings(judge=ChatModelSettings(endpoint=settings.endpoint)))
