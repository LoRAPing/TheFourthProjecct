import logging
from pathlib import Path

import pytest

from kant4.app.api.readiness import (
    ServiceReadiness,
    build_unready_readiness,
    inspect_service_readiness,
)
from kant4.shared_model.types import RetrievalMode
from kant4.util import (
    EmbeddingSettings,
    IndexSettings,
    ModelEndpointSettings,
    RetrievalModeSetting,
    RetrievalSettings,
    Settings,
)
from tests.rag.builders import FIXTURE_INDEX_NAME

READINESS_LOGGER_NAME = "kant4.app.api.readiness"


def find_readiness_messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == READINESS_LOGGER_NAME
    ]


def test_inspect_service_readiness_is_ready_on_a_written_index(
    indexed_settings: Settings,
) -> None:
    readiness = inspect_service_readiness(indexed_settings)
    assert readiness.index_ready
    assert readiness.services is not None
    assert readiness.index_name == FIXTURE_INDEX_NAME
    assert readiness.services.manifest.index_name == FIXTURE_INDEX_NAME


def test_inspect_service_readiness_is_not_ready_without_index_and_logs_it(
    app_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    readiness = inspect_service_readiness(app_settings)
    assert not readiness.index_ready
    assert readiness.services is None
    assert readiness.index_name == FIXTURE_INDEX_NAME
    messages = find_readiness_messages(caplog)
    assert len(messages) == 1
    assert FIXTURE_INDEX_NAME in messages[0]


def test_inspect_service_readiness_is_not_ready_when_embedder_differs_and_logs_cause(
    indexed_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    other_embedding = EmbeddingSettings(
        endpoint=ModelEndpointSettings(model_name="another-embedding"),
        max_input_tokens=indexed_settings.embedding.max_input_tokens,
    )
    other_settings = indexed_settings.model_copy(update={"embedding": other_embedding})
    readiness = inspect_service_readiness(other_settings)
    assert not readiness.index_ready
    messages = find_readiness_messages(caplog)
    assert len(messages) == 1
    assert "임베더" in messages[0]


def test_inspect_service_readiness_is_not_ready_when_index_file_is_broken(
    indexed_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    index_file = indexed_settings.index.directory / f"{FIXTURE_INDEX_NAME}.json"
    index_file.write_text("{ broken", encoding="utf-8")
    readiness = inspect_service_readiness(indexed_settings)
    assert not readiness.index_ready
    assert len(find_readiness_messages(caplog)) == 1


def test_inspect_service_readiness_keeps_default_mode_from_settings(
    tmp_path: Path,
) -> None:
    settings = Settings(
        retrieval=RetrievalSettings(default_mode=RetrievalModeSetting.NAIVE),
        index=IndexSettings(directory=tmp_path),
    )
    readiness = inspect_service_readiness(settings)
    assert readiness.default_retrieval_mode is RetrievalMode.NAIVE


def test_build_unready_readiness_has_no_services_and_the_configured_index_name() -> (
    None
):
    readiness = build_unready_readiness(Settings())
    assert isinstance(readiness, ServiceReadiness)
    assert readiness.services is None
    assert not readiness.index_ready
    assert readiness.index_name == Settings().index.name
    assert readiness.default_retrieval_mode is RetrievalMode.HYBRID
