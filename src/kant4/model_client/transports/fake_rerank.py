from kant4.model_client.transports.types import RerankReply, RerankRequest


def calculate_word_overlap_score(query: str, text: str) -> float:
    query_words = set(query.lower().split())
    if not query_words:
        return 0.0
    text_words = set(text.lower().split())
    return len(query_words & text_words) / len(query_words)


class FakeRerankTransport:
    def __init__(self) -> None:
        self.received_requests: list[RerankRequest] = []

    def send_rerank_request(self, request: RerankRequest) -> RerankReply:
        self.received_requests.append(request)
        return RerankReply(
            scores=[
                calculate_word_overlap_score(request.query, text)
                for text in request.texts
            ]
        )
