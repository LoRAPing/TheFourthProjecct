from dataclasses import dataclass
from typing import Literal

ExclusionCode = Literal[
    "invalid_answer",
    "token_limit",
    "invalid_clarification",
    "missing_evidence",
    "unconfirmed_source",
    "evidence_conflict",
]


@dataclass(frozen=True)
class ExcludedReason:
    code: ExclusionCode
    detail: str
    token_count: int | None = None
