import pytest

from kant4.model_client.embedding import (
    EmbedderSpec,
    TransportBackedEmbedder,
    build_embedder_id,
)
from kant4.model_client.embedding.client import build_prefix_label
from kant4.model_client.transports import (
    EmbeddingReply,
    EmbeddingRequest,
    FakeEmbeddingTransport,
)
from kant4.shared_model.errors import IngestError, InvalidInputError, ModelCallError
from tests.model_client.builders import (
    TEST_DIMENSION,
    TEST_DOCUMENT_PREFIX,
    TEST_EMBEDDING_MODEL_NAME,
    TEST_MAX_INPUT_TOKENS,
    TEST_QUERY_PREFIX,
    TEST_TIMEOUT_SECONDS,
    build_embedder,
    build_embedder_spec,
)
from tests.model_client.conformance import (
    assert_embedder_conforms,
    assert_embedder_converts_call_failure,
    assert_embedder_converts_timeout,
)
from tests.model_client.failing_transports import (
    LEAKY_FAILURE_MESSAGE,
    ConnectionFailureEmbeddingTransport,
    TimeoutEmbeddingTransport,
)

DIFFERENT_MAX_INPUT_TOKENS = 64
DIFFERENT_DIMENSION = 8
TWO_TEXTS = ["배송 지연", "선적 서류"]
NON_UNIT_VECTOR_ROWS = [[3.0] + [0.0] * (TEST_DIMENSION - 2) + [4.0]]


class FixedEmbeddingTransport:
    def __init__(self, vectors: list[list[float]]) -> None:
        self._vectors = vectors

    def send_embedding_request(self, request: EmbeddingRequest) -> EmbeddingReply:
        return EmbeddingReply(vectors=self._vectors)


def build_words(word_count: int) -> str:
    return " ".join(["단어"] * word_count)


def test_transport_backed_embedder_conforms_to_embedder_contract() -> None:
    assert_embedder_conforms(build_embedder())


def test_transport_backed_embedder_converts_timeout() -> None:
    assert_embedder_converts_timeout(build_embedder(TimeoutEmbeddingTransport()))


def test_transport_backed_embedder_converts_call_failure() -> None:
    assert_embedder_converts_call_failure(
        build_embedder(ConnectionFailureEmbeddingTransport())
    )


@pytest.mark.parametrize(
    "transport", [TimeoutEmbeddingTransport(), ConnectionFailureEmbeddingTransport()]
)
def test_transport_backed_embedder_hides_transport_failure_message(
    transport: TimeoutEmbeddingTransport | ConnectionFailureEmbeddingTransport,
) -> None:
    with pytest.raises(ModelCallError) as raised:
        build_embedder(transport).embed_query("질문")
    assert LEAKY_FAILURE_MESSAGE not in raised.value.message
    assert "leaky-value" not in raised.value.message


def test_embedder_exposes_spec_values() -> None:
    embedder = build_embedder()
    assert embedder.dimension == TEST_DIMENSION
    assert embedder.max_input_tokens == TEST_MAX_INPUT_TOKENS


def test_embedder_id_contains_model_prefix_normalization_length_and_dimension() -> None:
    embedder_id = build_embedder().embedder_id
    assert embedder_id == (
        f"{TEST_EMBEDDING_MODEL_NAME}|prefix=query:%20/passage:%20"
        f"|norm=l2|max={TEST_MAX_INPUT_TOKENS}|dim={TEST_DIMENSION}"
    )


@pytest.mark.parametrize(
    "changed_spec",
    [
        build_embedder_spec(max_input_tokens=DIFFERENT_MAX_INPUT_TOKENS),
        build_embedder_spec(query_prefix=""),
        build_embedder_spec(document_prefix="doc: "),
        EmbedderSpec(
            model_name="other-model",
            dimension=TEST_DIMENSION,
            max_input_tokens=TEST_MAX_INPUT_TOKENS,
            query_prefix=TEST_QUERY_PREFIX,
            document_prefix=TEST_DOCUMENT_PREFIX,
            timeout_seconds=TEST_TIMEOUT_SECONDS,
        ),
        EmbedderSpec(
            model_name=TEST_EMBEDDING_MODEL_NAME,
            dimension=DIFFERENT_DIMENSION,
            max_input_tokens=TEST_MAX_INPUT_TOKENS,
            query_prefix=TEST_QUERY_PREFIX,
            document_prefix=TEST_DOCUMENT_PREFIX,
            timeout_seconds=TEST_TIMEOUT_SECONDS,
        ),
    ],
)
def test_embedder_id_changes_when_identity_component_changes(
    changed_spec: EmbedderSpec,
) -> None:
    assert build_embedder_id(changed_spec) != build_embedder_id(build_embedder_spec())


def test_embedder_id_ignores_timeout() -> None:
    slower_spec = EmbedderSpec(
        model_name=TEST_EMBEDDING_MODEL_NAME,
        dimension=TEST_DIMENSION,
        max_input_tokens=TEST_MAX_INPUT_TOKENS,
        query_prefix=TEST_QUERY_PREFIX,
        document_prefix=TEST_DOCUMENT_PREFIX,
        timeout_seconds=TEST_TIMEOUT_SECONDS * 2,
    )
    assert build_embedder_id(slower_spec) == build_embedder_id(build_embedder_spec())


def test_build_prefix_label_marks_empty_prefix() -> None:
    assert build_prefix_label("") == "none"


def test_count_tokens_includes_document_prefix() -> None:
    embedder = build_embedder()
    assert embedder.count_tokens("가 나") == len("passage: 가 나".split())


def test_embed_chunks_sends_document_prefix_and_timeout_to_transport() -> None:
    transport = FakeEmbeddingTransport(TEST_DIMENSION)
    build_embedder(transport).embed_chunks(TWO_TEXTS)
    request = transport.received_requests[0]
    assert request.texts == tuple(TEST_DOCUMENT_PREFIX + text for text in TWO_TEXTS)
    assert request.timeout_seconds == TEST_TIMEOUT_SECONDS
    assert request.model_name == TEST_EMBEDDING_MODEL_NAME


def test_embed_query_sends_query_prefix_and_timeout_to_transport() -> None:
    transport = FakeEmbeddingTransport(TEST_DIMENSION)
    build_embedder(transport).embed_query("질문")
    request = transport.received_requests[0]
    assert request.texts == (TEST_QUERY_PREFIX + "질문",)
    assert request.timeout_seconds == TEST_TIMEOUT_SECONDS


def test_embed_chunks_returns_empty_list_without_calling_transport() -> None:
    transport = FakeEmbeddingTransport(TEST_DIMENSION)
    assert build_embedder(transport).embed_chunks([]) == []
    assert transport.received_requests == []


def test_embed_chunks_accepts_input_exactly_at_limit() -> None:
    embedder = build_embedder()
    at_limit_text = build_words(TEST_MAX_INPUT_TOKENS - 1)
    assert embedder.count_tokens(at_limit_text) == TEST_MAX_INPUT_TOKENS
    assert len(embedder.embed_chunks([at_limit_text])) == 1


def test_embed_chunks_raises_ingest_error_naming_over_limit_index() -> None:
    transport = FakeEmbeddingTransport(TEST_DIMENSION)
    over_limit_text = build_words(TEST_MAX_INPUT_TOKENS)
    with pytest.raises(IngestError, match="1번"):
        build_embedder(transport).embed_chunks(["짧은 문서", over_limit_text])
    assert transport.received_requests == []


def test_embed_query_raises_invalid_input_error_over_limit() -> None:
    transport = FakeEmbeddingTransport(TEST_DIMENSION)
    over_limit_text = build_words(TEST_MAX_INPUT_TOKENS)
    with pytest.raises(InvalidInputError):
        build_embedder(transport).embed_query(over_limit_text)
    assert transport.received_requests == []


def test_embed_query_counts_query_prefix_not_document_prefix() -> None:
    spec = build_embedder_spec(query_prefix="", document_prefix="a b c ")
    embedder = build_embedder(spec=spec)
    query_at_limit = build_words(TEST_MAX_INPUT_TOKENS)
    assert len(embedder.embed_query(query_at_limit)) == TEST_DIMENSION
    with pytest.raises(IngestError):
        embedder.embed_chunks([query_at_limit])


def test_embedder_normalizes_vectors_returned_by_transport() -> None:
    embedder = build_embedder(FixedEmbeddingTransport(NON_UNIT_VECTOR_ROWS))
    vector = embedder.embed_query("질문")
    assert vector[0] == pytest.approx(0.6)
    assert vector[-1] == pytest.approx(0.8)


def test_embedder_rejects_wrong_number_of_vectors() -> None:
    embedder = build_embedder(FixedEmbeddingTransport(NON_UNIT_VECTOR_ROWS))
    with pytest.raises(ModelCallError, match="개수"):
        embedder.embed_chunks(TWO_TEXTS)


def test_embedder_rejects_vector_with_wrong_dimension() -> None:
    embedder = build_embedder(FixedEmbeddingTransport([[1.0, 0.0]]))
    with pytest.raises(ModelCallError, match="차원"):
        embedder.embed_query("질문")


def test_embedder_rejects_zero_length_vector() -> None:
    embedder = build_embedder(FixedEmbeddingTransport([[0.0] * TEST_DIMENSION]))
    with pytest.raises(ModelCallError, match="길이가 0"):
        embedder.embed_query("질문")


def test_transport_backed_embedder_is_constructible_directly() -> None:
    embedder = TransportBackedEmbedder(
        FakeEmbeddingTransport(TEST_DIMENSION), build_embedder_spec(), len
    )
    assert embedder.count_tokens("abc") == len(TEST_DOCUMENT_PREFIX + "abc")
