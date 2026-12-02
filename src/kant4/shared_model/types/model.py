from enum import StrEnum
from typing import Literal

from pydantic import Field

from kant4.shared_model.types.base import ContractModel


class ModelRole(StrEnum):
    BASE = "base"
    TUNED = "tuned"
    JUDGE = "judge"


class ModelRef(ContractModel):
    role: ModelRole
    model_name: str
    base_model_id: str | None = None
    adapter_commit_sha: str | None = None


class GenConfig(ContractModel):
    do_sample: bool
    temperature: float | None = None
    max_new_tokens: int = Field(ge=1)
    stop_tokens: list[str] = Field(default_factory=list)


class ChatMessage(ContractModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ModelInput(ContractModel):
    messages: list[ChatMessage]
    chunks_used: list[str]
    prompt_version: str
    token_count: int | None = None
    input_hash: str


class TokenUsage(ContractModel):
    input_tokens: int | None = None
    output_tokens: int | None = None


class ModelResponse(ContractModel):
    text: str
    status: Literal["completed", "truncated"]
    latency_ms: float | None = None
    token_usage: TokenUsage | None = None
