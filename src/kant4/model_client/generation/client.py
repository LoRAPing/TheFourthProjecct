from kant4.model_client.generation.chat_call import request_chat_response
from kant4.model_client.transports import ChatTransport
from kant4.shared_model.types import GenConfig, ModelInput, ModelRef, ModelResponse


class TransportBackedGenerator:
    def __init__(
        self, transport: ChatTransport, model_ref: ModelRef, timeout_seconds: float
    ) -> None:
        self._transport = transport
        self._model_ref = model_ref
        self._timeout_seconds = timeout_seconds

    @property
    def model_ref(self) -> ModelRef:
        return self._model_ref

    async def generate_response(
        self, model_input: ModelInput, gen_config: GenConfig
    ) -> ModelResponse:
        return await request_chat_response(
            self._transport,
            self._model_ref,
            self._timeout_seconds,
            model_input,
            gen_config,
        )
