import math
from collections.abc import Awaitable, Callable, Sequence

import pytest

from kant4.shared_model.errors import (
    IngestError,
    InvalidInputError,
    ModelCallError,
    ModelTimeoutError,
)
from kant4.shared_model.interfaces import Embedder, Generator, Judge, Reranker
from kant4.shared_model.types import GenConfig, ModelInput, ModelRef, ModelResponse
from tests.shared_model.factories import build_gen_config, build_model_input

VECTOR_TOLERANCE = 1e-6
SAMPLE_DOCUMENTS = ["배송 지연 보상 규정", "선적 서류 제출 기한", "통관 절차 안내"]
SAMPLE_QUERY = "배송 지연 보상"
SAMPLE_WORD = "단어"
OVER_LIMIT_MARGIN_FACTOR = 2
MAX_GROWTH_STEPS = 24

ModelCall = Callable[[ModelInput, GenConfig], Awaitable[ModelResponse]]


def calculate_vector_length(vector: Sequence[float]) -> float:
    return math.sqrt(math.fsum(value * value for value in vector))


def assert_vectors_match(left: Sequence[float], right: Sequence[float]) -> None:
    assert list(left) == pytest.approx(list(right), abs=VECTOR_TOLERANCE)


def assert_unit_vector(vector: Sequence[float], dimension: int) -> None:
    assert len(vector) == dimension
    assert calculate_vector_length(vector) == pytest.approx(1.0, abs=VECTOR_TOLERANCE)


def build_text_over_limit(embedder: Embedder) -> str:
    text = SAMPLE_WORD
    limit = embedder.max_input_tokens * OVER_LIMIT_MARGIN_FACTOR
    for _ in range(MAX_GROWTH_STEPS):
        if embedder.count_tokens(text) > limit:
            return text
        text = f"{text} {text}"
    raise AssertionError("한도를 넘는 입력을 만들지 못했다")


def assert_embedder_handles_empty_input(embedder: Embedder) -> None:
    assert embedder.embed_chunks([]) == []


def assert_embedder_keeps_order_and_length(embedder: Embedder) -> None:
    vectors = embedder.embed_chunks(SAMPLE_DOCUMENTS)
    assert len(vectors) == len(SAMPLE_DOCUMENTS)
    for text, vector in zip(SAMPLE_DOCUMENTS, vectors, strict=True):
        assert_vectors_match(vector, embedder.embed_chunks([text])[0])
    reversed_vectors = embedder.embed_chunks(list(reversed(SAMPLE_DOCUMENTS)))
    for vector, reversed_vector in zip(
        vectors, reversed(reversed_vectors), strict=True
    ):
        assert_vectors_match(vector, reversed_vector)


def assert_embedder_normalizes_vectors(embedder: Embedder) -> None:
    for vector in embedder.embed_chunks(SAMPLE_DOCUMENTS):
        assert_unit_vector(vector, embedder.dimension)
    assert_unit_vector(embedder.embed_query(SAMPLE_QUERY), embedder.dimension)


def assert_embedder_is_deterministic(embedder: Embedder) -> None:
    first_vectors = embedder.embed_chunks(SAMPLE_DOCUMENTS)
    second_vectors = embedder.embed_chunks(SAMPLE_DOCUMENTS)
    for first_vector, second_vector in zip(first_vectors, second_vectors, strict=True):
        assert_vectors_match(first_vector, second_vector)
    assert_vectors_match(
        embedder.embed_query(SAMPLE_QUERY), embedder.embed_query(SAMPLE_QUERY)
    )


def assert_embedder_rejects_over_limit_input(embedder: Embedder) -> None:
    over_limit_text = build_text_over_limit(embedder)
    with pytest.raises(IngestError):
        embedder.embed_chunks([SAMPLE_DOCUMENTS[0], over_limit_text])
    with pytest.raises(InvalidInputError):
        embedder.embed_query(over_limit_text)


def assert_embedder_id_names_dimension_and_limit(embedder: Embedder) -> None:
    assert str(embedder.dimension) in embedder.embedder_id
    assert str(embedder.max_input_tokens) in embedder.embedder_id


def assert_embedder_conforms(embedder: Embedder) -> None:
    assert isinstance(embedder, Embedder)
    assert embedder.embedder_id
    assert_embedder_id_names_dimension_and_limit(embedder)
    assert embedder.dimension >= 1
    assert embedder.max_input_tokens >= 1
    assert embedder.count_tokens(SAMPLE_DOCUMENTS[0]) >= 1
    assert_embedder_handles_empty_input(embedder)
    assert_embedder_keeps_order_and_length(embedder)
    assert_embedder_normalizes_vectors(embedder)
    assert_embedder_is_deterministic(embedder)
    assert_embedder_rejects_over_limit_input(embedder)


def assert_embedder_converts_timeout(timing_out_embedder: Embedder) -> None:
    with pytest.raises(ModelTimeoutError):
        timing_out_embedder.embed_query(SAMPLE_QUERY)
    with pytest.raises(ModelTimeoutError):
        timing_out_embedder.embed_chunks(SAMPLE_DOCUMENTS)


def assert_embedder_converts_call_failure(failing_embedder: Embedder) -> None:
    with pytest.raises(ModelCallError) as query_failure:
        failing_embedder.embed_query(SAMPLE_QUERY)
    assert not isinstance(query_failure.value, ModelTimeoutError)
    with pytest.raises(ModelCallError) as chunks_failure:
        failing_embedder.embed_chunks(SAMPLE_DOCUMENTS)
    assert not isinstance(chunks_failure.value, ModelTimeoutError)


def assert_reranker_conforms(reranker: Reranker) -> None:
    assert isinstance(reranker, Reranker)
    assert reranker.reranker_id
    assert reranker.max_input_tokens >= 1
    assert reranker.score_chunks(SAMPLE_QUERY, []) == []
    scores = reranker.score_chunks(SAMPLE_QUERY, SAMPLE_DOCUMENTS)
    assert len(scores) == len(SAMPLE_DOCUMENTS)
    assert all(isinstance(score, float) for score in scores)
    assert_reranker_keeps_order(reranker, scores)
    assert_reranker_is_deterministic(reranker, scores)


def assert_reranker_keeps_order(reranker: Reranker, scores: Sequence[float]) -> None:
    reversed_scores = reranker.score_chunks(
        SAMPLE_QUERY, list(reversed(SAMPLE_DOCUMENTS))
    )
    assert list(scores) == pytest.approx(
        list(reversed(reversed_scores)), abs=VECTOR_TOLERANCE
    )


def assert_reranker_is_deterministic(
    reranker: Reranker, scores: Sequence[float]
) -> None:
    repeated_scores = reranker.score_chunks(SAMPLE_QUERY, SAMPLE_DOCUMENTS)
    assert list(scores) == pytest.approx(repeated_scores, abs=VECTOR_TOLERANCE)


def assert_reranker_converts_timeout(timing_out_reranker: Reranker) -> None:
    with pytest.raises(ModelTimeoutError):
        timing_out_reranker.score_chunks(SAMPLE_QUERY, SAMPLE_DOCUMENTS)


def assert_reranker_converts_call_failure(failing_reranker: Reranker) -> None:
    with pytest.raises(ModelCallError) as failure:
        failing_reranker.score_chunks(SAMPLE_QUERY, SAMPLE_DOCUMENTS)
    assert not isinstance(failure.value, ModelTimeoutError)


async def assert_model_call_conforms(model_ref: ModelRef, call: ModelCall) -> None:
    assert model_ref.model_name
    model_input = build_model_input()
    gen_config = build_gen_config()
    first_response = await call(model_input, gen_config)
    second_response = await call(model_input, gen_config)
    assert isinstance(first_response, ModelResponse)
    assert first_response.status == "completed"
    assert first_response.text
    assert first_response.latency_ms is not None
    assert first_response.latency_ms >= 0
    assert (first_response.text, first_response.status) == (
        second_response.text,
        second_response.status,
    )


async def assert_model_call_reports_truncation(call: ModelCall) -> None:
    response = await call(build_model_input(), build_gen_config())
    assert response.status == "truncated"
    assert response.text


async def assert_model_call_converts_timeout(call: ModelCall) -> None:
    with pytest.raises(ModelTimeoutError):
        await call(build_model_input(), build_gen_config())


async def assert_model_call_converts_call_failure(call: ModelCall) -> None:
    with pytest.raises(ModelCallError) as failure:
        await call(build_model_input(), build_gen_config())
    assert not isinstance(failure.value, ModelTimeoutError)


async def assert_generator_conforms(generator: Generator) -> None:
    assert isinstance(generator, Generator)
    await assert_model_call_conforms(generator.model_ref, generator.generate_response)


async def assert_generator_reports_truncation(truncating_generator: Generator) -> None:
    await assert_model_call_reports_truncation(truncating_generator.generate_response)


async def assert_generator_converts_timeout(timing_out_generator: Generator) -> None:
    await assert_model_call_converts_timeout(timing_out_generator.generate_response)


async def assert_generator_converts_call_failure(failing_generator: Generator) -> None:
    await assert_model_call_converts_call_failure(failing_generator.generate_response)


async def assert_judge_conforms(judge: Judge) -> None:
    assert isinstance(judge, Judge)
    await assert_model_call_conforms(judge.model_ref, judge.request_judgement)


async def assert_judge_reports_truncation(truncating_judge: Judge) -> None:
    await assert_model_call_reports_truncation(truncating_judge.request_judgement)


async def assert_judge_converts_timeout(timing_out_judge: Judge) -> None:
    await assert_model_call_converts_timeout(timing_out_judge.request_judgement)


async def assert_judge_converts_call_failure(failing_judge: Judge) -> None:
    await assert_model_call_converts_call_failure(failing_judge.request_judgement)
