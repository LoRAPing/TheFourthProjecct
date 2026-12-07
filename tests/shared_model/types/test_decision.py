import pytest
from pydantic import ValidationError

from kant4.shared_model.types import TokenUsage, YesNoEstimate, YesNoQuestion


def test_yes_no_question_requires_instructions() -> None:
    with pytest.raises(ValidationError):
        YesNoQuestion(instructions="")


def test_yes_no_question_defaults_criteria_to_none() -> None:
    question = YesNoQuestion(instructions="지시")
    assert question.true_criterion is None
    assert question.false_criterion is None


@pytest.mark.parametrize("probability", [-0.01, 1.01])
def test_yes_no_estimate_rejects_probability_outside_zero_to_one(
    probability: float,
) -> None:
    with pytest.raises(ValidationError):
        YesNoEstimate(yes_probability=probability)


def test_yes_no_estimate_keeps_token_usage() -> None:
    estimate = YesNoEstimate(
        yes_probability=0.5, token_usage=TokenUsage(input_tokens=3, output_tokens=1)
    )
    assert estimate.token_usage == TokenUsage(input_tokens=3, output_tokens=1)
