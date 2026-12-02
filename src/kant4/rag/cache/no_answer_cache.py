from kant4.shared_model.types import QAResult


class NoAnswerCache:
    def find_answer(self, key: str) -> QAResult | None:
        return None

    def store_answer(self, key: str, result: QAResult) -> bool:
        return False
