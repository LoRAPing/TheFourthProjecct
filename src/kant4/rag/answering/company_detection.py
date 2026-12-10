import logging

from kant4.rag.prompting.instructions import (
    COMPANY_DETECTION_FALSE_CRITERION,
    COMPANY_DETECTION_INSTRUCTION,
    COMPANY_DETECTION_TRUE_CRITERION,
)
from kant4.shared_model.interfaces import YesNoDecider
from kant4.shared_model.types import YesNoQuestion

COMPANY_DETECTION_QUESTION = YesNoQuestion(
    instructions=COMPANY_DETECTION_INSTRUCTION,
    true_criterion=COMPANY_DETECTION_TRUE_CRITERION,
    false_criterion=COMPANY_DETECTION_FALSE_CRITERION,
)

logger = logging.getLogger(__name__)


class CompanyDetector:
    def __init__(self, decider: YesNoDecider, threshold: float) -> None:
        self._decider = decider
        self._threshold = threshold

    async def check_company_mentioned(self, question: str) -> bool:
        estimate = await self._decider.estimate_yes_probability(
            question, COMPANY_DETECTION_QUESTION
        )
        token_usage = estimate.token_usage
        if token_usage is not None:
            logger.debug(
                "회사 판정 사용량 input_tokens=%s output_tokens=%s",
                token_usage.input_tokens,
                token_usage.output_tokens,
            )
        return estimate.yes_probability >= self._threshold
