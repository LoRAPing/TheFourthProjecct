from kant4.model_client.transports.types import DecisionReply, DecisionRequest

ALWAYS_YES_PROBABILITY = 1.0


class FakeDecisionTransport:
    def __init__(self, yes_probability: float = ALWAYS_YES_PROBABILITY) -> None:
        self._yes_probability = yes_probability
        self.received_requests: list[DecisionRequest] = []

    async def send_decision_request(self, request: DecisionRequest) -> DecisionReply:
        self.received_requests.append(request)
        return DecisionReply(yes_probability=self._yes_probability)
