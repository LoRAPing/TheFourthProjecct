from datetime import datetime
from typing import Self

from pydantic import Field, model_validator

from kant4.shared_model.types.base import ContractModel
from kant4.shared_model.types.query import AnswerStatus, Citation
from kant4.shared_model.types.retrieval import RetrievalMode


class SessionTurn(ContractModel):
    request_id: str
    asked_at: datetime
    question: str
    retrieval_mode: RetrievalMode
    status: AnswerStatus
    answer: str
    citations: list[Citation] = Field(default_factory=list[Citation])


class SessionInfo(ContractModel):
    session_id: str
    created_at: datetime
    last_active_at: datetime
    expires_at: datetime | None = None
    turn_count: int = Field(ge=0)
    turns: list[SessionTurn] = Field(default_factory=list[SessionTurn])

    @model_validator(mode="after")
    def ensure_turns_within_turn_count(self) -> Self:
        if len(self.turns) > self.turn_count:
            raise ValueError("turns 개수는 turn_count를 넘을 수 없다")
        return self
