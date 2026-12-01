import importlib
import inspect
import logging

import pytest

from kant4.app.api.factory import API_TITLE, assemble_api_app, create_api_app
from kant4.app.cli import run_build_index_command
from kant4.app.request_context import RequestContextFactory
from kant4.observability import NoopTraceRecorder
from kant4.rag.session import NoSessionStore
from kant4.shared_model.errors import InvalidInputError
from kant4.shared_model.types import AnswerStatus, HealthResponse, RetrievalMode
from kant4.shared_model.version import CONTRACT_VERSION
from kant4.util import (
    EmbeddingSettings,
    ModelEndpointSettings,
    Settings,
    TransportKind,
)
from kant4.util.logging_setup import LOG_HANDLER_NAME
from tests.app.api.client import ApiTestClient
from tests.app.builders import (
    StubAnswerService,
    build_ready_readiness,
    build_stub_response,
)
from tests.rag.builders import FIXTURE_INDEX_NAME

EXPECTED_PATHS = {"/health", "/userquery", "/session/{session_id}"}


def find_console_handlers() -> list[logging.Handler]:
    return [
        handler
        for handler in logging.getLogger().handlers
        if handler.get_name() == LOG_HANDLER_NAME
    ]


def read_index_ready(client: ApiTestClient) -> bool:
    return HealthResponse.model_validate_json(client.get("/health").text).index_ready


def test_assemble_api_app_exposes_the_three_contract_paths() -> None:
    readiness = build_ready_readiness(
        StubAnswerService(build_stub_response(AnswerStatus.ABSTAINED))
    )
    app = assemble_api_app(
        readiness, RequestContextFactory(NoopTraceRecorder()), NoSessionStore()
    )
    assert set(app.openapi()["paths"]) == EXPECTED_PATHS
    assert app.title == API_TITLE
    assert app.version == CONTRACT_VERSION


def test_create_api_app_serves_a_ready_health_for_a_written_index(
    indexed_settings: Settings,
) -> None:
    client = ApiTestClient(create_api_app(indexed_settings))
    health = HealthResponse.model_validate_json(client.get("/health").text)
    assert health.index_ready
    assert health.index_name == FIXTURE_INDEX_NAME
    assert health.embedder_id
    assert set(health.supported_modes) == set(RetrievalMode)


def test_create_api_app_loads_settings_from_the_environment_when_none_is_given(
    indexed_settings: Settings,
) -> None:
    client = ApiTestClient(create_api_app())
    health = HealthResponse.model_validate_json(client.get("/health").text)
    assert health.index_ready
    assert health.index_name == indexed_settings.index.name


def test_create_api_app_starts_without_index_and_reports_not_ready(
    app_settings: Settings,
) -> None:
    client = ApiTestClient(create_api_app(app_settings))
    health = HealthResponse.model_validate_json(client.get("/health").text)
    assert not health.index_ready
    assert health.index_name == FIXTURE_INDEX_NAME


def test_create_api_app_does_not_pick_up_an_index_written_after_startup(
    app_settings: Settings,
) -> None:
    client = ApiTestClient(create_api_app(app_settings))
    assert not read_index_ready(client)
    assert run_build_index_command([]) == 0
    assert not read_index_ready(client)
    assert read_index_ready(ApiTestClient(create_api_app(app_settings)))


def test_create_api_app_installs_the_console_log_handler(
    app_settings: Settings,
) -> None:
    create_api_app(app_settings)
    assert len(find_console_handlers()) == 1


def test_create_api_app_raises_configuration_errors_at_startup(
    app_settings: Settings,
) -> None:
    local_embedding = EmbeddingSettings(
        endpoint=ModelEndpointSettings(
            transport=TransportKind.LOCAL, model_name="local-embedding"
        )
    )
    broken_settings = app_settings.model_copy(update={"embedding": local_embedding})
    with pytest.raises(InvalidInputError, match="미구현 전달 방식"):
        create_api_app(broken_settings)


def test_create_api_app_can_be_called_without_arguments_as_a_uvicorn_factory() -> None:
    factory = importlib.import_module("kant4.app.api").create_api_app
    parameters = inspect.signature(factory).parameters.values()
    assert all(
        parameter.default is not inspect.Parameter.empty for parameter in parameters
    )
