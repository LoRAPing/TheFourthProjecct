import json

from kant4.observability.trace_payloads import (
    build_generation_metadata_payload,
    build_messages_payload,
    build_model_response_metadata_payload,
    build_query_meta_payload,
    build_request_metadata_payload,
    build_retrieval_input_payload,
    build_retrieval_metadata_payload,
    build_retrieval_output_payload,
    build_usage_details,
)
from kant4.shared_model.types import ModelRole, QueryMeta, RetrievalMode, TokenUsage
from tests.shared_model.factories import (
    build_chunk,
    build_model_input,
    build_model_ref,
    build_model_response,
    build_retrieval_request,
    build_retrieval_result,
)

SAMPLE_LATENCY_MS = 12.5
SAMPLE_INPUT_TOKENS = 7
SAMPLE_OUTPUT_TOKENS = 9


def test_build_request_metadata_payload_carries_request_id() -> None:
    assert build_request_metadata_payload("request-1") == {"request_id": "request-1"}


def test_build_retrieval_input_payload_has_mode_and_k_without_query() -> None:
    assert build_retrieval_input_payload(build_retrieval_request()) == {
        "mode": "naive",
        "k": 3,
    }


def test_build_retrieval_output_payload_lists_rank_score_and_ids_without_body() -> None:
    payload = build_retrieval_output_payload(build_retrieval_result())
    assert payload == {
        "count": 1,
        "results": [
            {"rank": 1, "score": 0.5, "chunk_id": "doc-1#0", "doc_id": "doc-1"}
        ],
    }
    assert build_chunk().text not in json.dumps(payload, ensure_ascii=False)


def test_build_retrieval_metadata_payload_has_mode_k_count_and_latency() -> None:
    result = build_retrieval_result().model_copy(
        update={"latency_ms": SAMPLE_LATENCY_MS}
    )
    assert build_retrieval_metadata_payload(result) == {
        "mode": RetrievalMode.NAIVE.value,
        "k": 3,
        "count": 1,
        "latency_ms": SAMPLE_LATENCY_MS,
    }


def test_build_messages_payload_keeps_role_and_content_in_order() -> None:
    assert build_messages_payload(build_model_input()) == [
        {"role": "user", "content": "질문"}
    ]


def test_build_generation_metadata_payload_has_chunks_prompt_hash_and_tokens() -> None:
    assert build_generation_metadata_payload(build_model_input()) == {
        "chunks_used": ["doc-1#0"],
        "prompt_version": "v1",
        "input_hash": "hash-1",
        "token_count": None,
    }


def test_build_model_response_metadata_payload_has_status_latency_and_model_ref() -> (
    None
):
    response = build_model_response().model_copy(
        update={"latency_ms": SAMPLE_LATENCY_MS}
    )
    assert build_model_response_metadata_payload(build_model_ref(), response) == {
        "status": "completed",
        "latency_ms": SAMPLE_LATENCY_MS,
        "model_name": "fake-model",
        "model_role": ModelRole.BASE.value,
        "adapter_commit_sha": None,
    }


def test_build_usage_details_returns_none_without_token_usage() -> None:
    assert build_usage_details(None) is None


def test_build_usage_details_returns_none_when_no_token_is_known() -> None:
    assert build_usage_details(TokenUsage()) is None


def test_build_usage_details_keeps_unknown_tokens_out_instead_of_zero() -> None:
    assert build_usage_details(TokenUsage(input_tokens=SAMPLE_INPUT_TOKENS)) == {
        "input": SAMPLE_INPUT_TOKENS
    }
    assert build_usage_details(TokenUsage(output_tokens=SAMPLE_OUTPUT_TOKENS)) == {
        "output": SAMPLE_OUTPUT_TOKENS
    }


def test_build_usage_details_returns_both_known_tokens() -> None:
    usage = TokenUsage(
        input_tokens=SAMPLE_INPUT_TOKENS, output_tokens=SAMPLE_OUTPUT_TOKENS
    )
    assert build_usage_details(usage) == {
        "input": SAMPLE_INPUT_TOKENS,
        "output": SAMPLE_OUTPUT_TOKENS,
    }


def test_build_query_meta_payload_dumps_every_query_meta_field_as_json_values() -> None:
    meta = QueryMeta(
        retrieval_mode=RetrievalMode.HYBRID,
        latency_ms=SAMPLE_LATENCY_MS,
        model_role=ModelRole.TUNED,
    )
    payload = build_query_meta_payload(meta)
    assert set(payload) == set(QueryMeta.model_fields)
    assert payload["retrieval_mode"] == "hybrid"
    assert payload["model_role"] == "tuned"
    assert payload["input_tokens"] is None
    json.dumps(payload)
