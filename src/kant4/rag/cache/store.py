from typing import Protocol, runtime_checkable

from kant4.shared_model.types import QAResult


@runtime_checkable
class AnswerCache(Protocol):
    def find_answer(self, key: str) -> QAResult | None: ...

    def store_answer(self, key: str, result: QAResult) -> bool: ...
