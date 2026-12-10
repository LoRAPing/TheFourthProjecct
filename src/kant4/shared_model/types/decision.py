from pydantic import Field

from kant4.shared_model.types.base import ContractModel
from kant4.shared_model.types.model import TokenUsage


class YesNoQuestion(ContractModel):
    instructions: str = Field(min_length=1)
    true_criterion: str | None = None
    false_criterion: str | None = None


class YesNoEstimate(ContractModel):
    yes_probability: float = Field(ge=0, le=1)
    token_usage: TokenUsage | None = None
