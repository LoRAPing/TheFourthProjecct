from kant4.model_client.transports import (
    DecisionReply,
    DecisionRequest,
    DecisionTransport,
    translate_transport_errors,
)
from kant4.shared_model.types import TokenUsage, YesNoEstimate, YesNoQuestion

DECISION_ROLE_LABEL = "결정"


def calculate_decision_token_usage(reply: DecisionReply) -> TokenUsage | None:
    if reply.input_tokens is None and reply.output_tokens is None:
        return None
    return TokenUsage(
        input_tokens=reply.input_tokens, output_tokens=reply.output_tokens
    )


class TransportBackedYesNoDecider:
    def __init__(
        self, transport: DecisionTransport, model_name: str, timeout_seconds: float
    ) -> None:
        self._transport = transport
        self._model_name = model_name
        self._timeout_seconds = timeout_seconds

    async def estimate_yes_probability(
        self, state_text: str, question: YesNoQuestion
    ) -> YesNoEstimate:
        request = DecisionRequest(
            model_name=self._model_name,
            state_text=state_text,
            question=question,
            timeout_seconds=self._timeout_seconds,
        )
        with translate_transport_errors(DECISION_ROLE_LABEL):
            reply = await self._transport.send_decision_request(request)
        return YesNoEstimate(
            yes_probability=reply.yes_probability,
            token_usage=calculate_decision_token_usage(reply),
        )
