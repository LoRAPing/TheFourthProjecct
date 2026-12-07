from __future__ import annotations

from typing import TYPE_CHECKING

from kant4.finetune.evaluate.rag.errors import EvaluationSetupError
from kant4.util import EvaluationSettings

if TYPE_CHECKING:
    from openai import AsyncOpenAI

SDK_MAX_RETRIES = 0


def create_openai_client(settings: EvaluationSettings) -> AsyncOpenAI:
    from openai import AsyncOpenAI, OpenAIError

    try:
        return AsyncOpenAI(
            max_retries=SDK_MAX_RETRIES, timeout=settings.timeout_seconds
        )
    except OpenAIError as error:
        raise EvaluationSetupError(
            "OpenAI 클라이언트를 만들지 못했다. OPENAI_API_KEY 환경변수를 확인한다 "
            f"({type(error).__name__})"
        ) from error
