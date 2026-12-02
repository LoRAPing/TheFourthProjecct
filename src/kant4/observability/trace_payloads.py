from pydantic import JsonValue

from kant4.shared_model.types import (
    ModelInput,
    ModelRef,
    ModelResponse,
    QueryMeta,
    RetrievalRequest,
    RetrievalResult,
    TokenUsage,
)

USAGE_INPUT_KEY = "input"
USAGE_OUTPUT_KEY = "output"


def build_request_metadata_payload(request_id: str) -> dict[str, JsonValue]:
    return {"request_id": request_id}


def build_retrieval_input_payload(request: RetrievalRequest) -> dict[str, JsonValue]:
    return {"mode": request.mode.value, "k": request.k}


def build_retrieval_output_payload(result: RetrievalResult) -> dict[str, JsonValue]:
    ranked_results: list[JsonValue] = [
        {
            "rank": retrieved.rank,
            "score": retrieved.score,
            "chunk_id": retrieved.chunk.chunk_id,
            "doc_id": retrieved.chunk.doc_id,
        }
        for retrieved in result.chunks
    ]
    return {"count": len(result.chunks), "results": ranked_results}


def build_retrieval_metadata_payload(
    result: RetrievalResult,
) -> dict[str, JsonValue]:
    return {
        "mode": result.mode.value,
        "k": result.k,
        "count": len(result.chunks),
        "latency_ms": result.latency_ms,
    }


def build_messages_payload(model_input: ModelInput) -> list[JsonValue]:
    return [
        {"role": message.role, "content": message.content}
        for message in model_input.messages
    ]


def build_generation_metadata_payload(
    model_input: ModelInput,
) -> dict[str, JsonValue]:
    chunks_used: list[JsonValue] = [chunk_id for chunk_id in model_input.chunks_used]
    return {
        "chunks_used": chunks_used,
        "prompt_version": model_input.prompt_version,
        "input_hash": model_input.input_hash,
        "token_count": model_input.token_count,
    }


def build_model_response_metadata_payload(
    model_ref: ModelRef, response: ModelResponse
) -> dict[str, JsonValue]:
    return {
        "status": response.status,
        "latency_ms": response.latency_ms,
        "model_name": model_ref.model_name,
        "model_role": model_ref.role.value,
        "adapter_commit_sha": model_ref.adapter_commit_sha,
    }


def build_usage_details(token_usage: TokenUsage | None) -> dict[str, int] | None:
    if token_usage is None:
        return None
    usage_details: dict[str, int] = {}
    if token_usage.input_tokens is not None:
        usage_details[USAGE_INPUT_KEY] = token_usage.input_tokens
    if token_usage.output_tokens is not None:
        usage_details[USAGE_OUTPUT_KEY] = token_usage.output_tokens
    return usage_details or None


def build_query_meta_payload(meta: QueryMeta) -> dict[str, JsonValue]:
    return meta.model_dump(mode="json")
