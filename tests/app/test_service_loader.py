import pytest

from kant4.app.service_loader import load_answering_services
from kant4.shared_model.errors import IndexNotReadyError
from kant4.shared_model.interfaces import AnswerService, Retriever
from kant4.shared_model.types import AnswerStatus, RetrievalMode
from kant4.util import (
    EmbeddingSettings,
    ModelEndpointSettings,
    Settings,
)
from tests.rag.builders import (
    FIXTURE_INDEX_NAME,
    SAMPLE_QUESTION,
    build_query_request,
    build_request_context,
)


def test_load_answering_services_returns_none_when_no_index_exists(
    app_settings: Settings,
) -> None:
    assert load_answering_services(app_settings) is None


def test_load_answering_services_builds_services_on_the_written_index(
    indexed_settings: Settings,
) -> None:
    services = load_answering_services(indexed_settings)
    assert services is not None
    assert services.manifest.index_name == FIXTURE_INDEX_NAME
    assert isinstance(services.retriever, Retriever)
    assert isinstance(services.answer_service, AnswerService)
    assert services.retriever.index == services.manifest
    assert set(services.retriever.supported_modes) == set(RetrievalMode)


async def test_load_answering_services_answers_a_question_from_the_index(
    indexed_settings: Settings,
) -> None:
    services = load_answering_services(indexed_settings)
    assert services is not None
    result = await services.answer_service.answer_question(
        build_query_request(SAMPLE_QUESTION), build_request_context()
    )
    assert result.response.status is AnswerStatus.ANSWERED


def test_load_answering_services_rejects_index_made_with_another_embedder(
    indexed_settings: Settings,
) -> None:
    other_embedding = EmbeddingSettings(
        endpoint=ModelEndpointSettings(model_name="another-embedding"),
        max_input_tokens=indexed_settings.embedding.max_input_tokens,
    )
    other_settings = indexed_settings.model_copy(update={"embedding": other_embedding})
    with pytest.raises(IndexNotReadyError, match="임베더"):
        load_answering_services(other_settings)
