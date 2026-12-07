from kant4.model_client.transports.types import ChatRequest


def build_openai_chat_body(request: ChatRequest) -> dict[str, object]:
    body: dict[str, object] = {
        "model": request.model_name,
        "messages": [
            {"role": message.role, "content": message.content}
            for message in request.messages
        ],
        "max_completion_tokens": request.max_new_tokens,
    }
    if request.temperature is not None:
        body["temperature"] = request.temperature
    if request.stop_tokens:
        body["stop"] = list(request.stop_tokens)
    return body
