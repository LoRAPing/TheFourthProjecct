from http import HTTPStatus

from kant4.app.api.factory import assemble_api_app
from kant4.app.api.readiness import ServiceReadiness
from kant4.app.api.routers.health import build_health_response
from kant4.app.request_context import RequestContextFactory
from kant4.observability import NoopTraceRecorder
from kant4.rag.session import NoSessionStore
from kant4.shared_model.types import AnswerStatus, HealthResponse, RetrievalMode
from tests.app.api.client import ApiTestClient
from tests.app.builders import (
    StubAnswerService,
    build_ready_readiness,
    build_stub_response,
)
from tests.model_client.builders import build_embedder


def build_client(readiness: ServiceReadiness) -> ApiTestClient:
    return ApiTestClient(
        assemble_api_app(
            readiness, RequestContextFactory(NoopTraceRecorder()), NoSessionStore()
        )
    )


def build_ready_stub_readiness() -> ServiceReadiness:
    return build_ready_readiness(
        StubAnswerService(build_stub_response(AnswerStatus.ABSTAINED))
    )


def test_build_health_response_describes_the_loaded_index() -> None:
    readiness = build_ready_stub_readiness()
    health = build_health_response(readiness)
    assert health.index_ready
    assert health.index_name == readiness.index_name
    assert health.embedder_id == build_embedder().embedder_id
    assert set(health.supported_modes) == set(RetrievalMode)


def test_build_health_response_reports_not_ready_with_only_the_index_name() -> None:
    readiness = ServiceReadiness(
        index_name="missing-index", default_retrieval_mode=RetrievalMode.HYBRID
    )
    health = build_health_response(readiness)
    assert health == HealthResponse(index_ready=False, index_name="missing-index")
    assert health.embedder_id is None
    assert health.supported_modes == []


def test_get_health_returns_ready_body_for_a_loaded_index() -> None:
    response = build_client(build_ready_stub_readiness()).get("/health")
    assert response.status_code == HTTPStatus.OK
    health = HealthResponse.model_validate_json(response.text)
    assert health.status == "ok"
    assert health.index_ready
    assert health.embedder_id == build_embedder().embedder_id
    assert set(health.supported_modes) == set(RetrievalMode)


def test_get_health_returns_200_with_index_ready_false_without_index() -> None:
    readiness = ServiceReadiness(
        index_name="missing-index", default_retrieval_mode=RetrievalMode.HYBRID
    )
    response = build_client(readiness).get("/health")
    assert response.status_code == HTTPStatus.OK
    assert response.json() == {
        "status": "ok",
        "index_ready": False,
        "index_name": "missing-index",
        "embedder_id": None,
        "supported_modes": [],
    }
