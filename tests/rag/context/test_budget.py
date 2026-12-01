from dataclasses import FrozenInstanceError

import pytest

from kant4.rag.context import TokenBudget
from kant4.util import ContextSettings
from tests.shared_model.helpers import assign_attribute

MAX_INPUT = 1000
RESERVED = 200


def test_context_token_limit_is_input_limit_minus_reserved_output() -> None:
    budget = TokenBudget(max_input_tokens=MAX_INPUT, reserved_output_tokens=RESERVED)
    assert budget.context_token_limit == MAX_INPUT - RESERVED


def test_token_budget_is_immutable() -> None:
    budget = TokenBudget(max_input_tokens=1000, reserved_output_tokens=200)
    with pytest.raises(FrozenInstanceError):
        assign_attribute(budget, "max_input_tokens", 5)


def test_token_budget_takes_values_from_context_settings() -> None:
    settings = ContextSettings()
    budget = TokenBudget(settings.max_input_tokens, settings.reserved_output_tokens)
    assert budget.context_token_limit == (
        settings.max_input_tokens - settings.reserved_output_tokens
    )
