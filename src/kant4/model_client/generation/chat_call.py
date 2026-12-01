import time

from kant4.model_client.transports import (
    ChatReply,
    ChatRequest,
    ChatTransport,
    translate_transport_errors,
)
from kant4.shared_model.types import (
    GenConfig,
    ModelInput,
    ModelRef,
    ModelResponse,
    TokenUsage,
)

CHAT_ROLE_LABEL = "대화"
MILLISECONDS_PER_SECOND = 1000.0


def build_chat_request(
    model_ref: ModelRef,
    timeout_seconds: float,
    model_input: ModelInput,
    gen_config: GenConfig,
) -> ChatRequest:
    return ChatRequest(
        model_name=model_ref.model_name,
        messages=tuple(model_input.messages),
        do_sample=gen_config.do_sample,
        temperature=gen_config.temperature,
        max_new_tokens=gen_config.max_new_tokens,
        stop_tokens=tuple(gen_config.stop_tokens),
        timeout_seconds=timeout_seconds,
    )


def calculate_token_usage(reply: ChatReply) -> TokenUsage | None:
    if reply.input_tokens is None and reply.output_tokens is None:
        return None
    return TokenUsage(
        input_tokens=reply.input_tokens, output_tokens=reply.output_tokens
    )


def convert_reply_to_response(reply: ChatReply, latency_ms: float) -> ModelResponse:
    return ModelResponse(
        text=reply.text,
        status="truncated" if reply.finish_reason == "length" else "completed",
        latency_ms=latency_ms,
        token_usage=calculate_token_usage(reply),
    )


async def request_chat_response(
    transport: ChatTransport,
    model_ref: ModelRef,
    timeout_seconds: float,
    model_input: ModelInput,
    gen_config: GenConfig,
) -> ModelResponse:
    request = build_chat_request(model_ref, timeout_seconds, model_input, gen_config)
    started_at = time.perf_counter()
    with translate_transport_errors(CHAT_ROLE_LABEL):
        reply = await transport.send_chat_request(request)
    elapsed_ms = (time.perf_counter() - started_at) * MILLISECONDS_PER_SECOND
    return convert_reply_to_response(reply, elapsed_ms)
