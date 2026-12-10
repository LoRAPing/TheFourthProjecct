from dataclasses import dataclass


@dataclass(frozen=True)
class TokenBudget:
    max_input_tokens: int
    reserved_output_tokens: int

    @property
    def context_token_limit(self) -> int:
        return self.max_input_tokens - self.reserved_output_tokens
