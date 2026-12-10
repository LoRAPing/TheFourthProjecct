import logging
from collections.abc import Callable
from http import HTTPStatus
from typing import Protocol

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from kant4.app.api import factory, shutdown
from kant4.app.api.factory import assemble_api_app, create_api_app
from kant4.app.api.shutdown import release_service_resources
from kant4.app.request_context import RequestContextFactory
from kant4.observability import NoopTraceRecorder
from kant4.rag.session import NoSessionStore
from kant4.shared_model.types import AnswerStatus
from kant4.util import Settings
from tests.app.api.client import adapt_test_client
from tests.app.api.test_session_flow import enable_postgres_session_store
from tests.app.builders import (
    StubAnswerService,
    build_ready_readiness,
    build_stub_response,
)
from tests.rag.session.fakes import FakeSessionDatabase

RELEASE_ACTIONS = (
    "flush_trace_recorder",
    "clear_trace_recorder_cache",
    "close_rag_resources",
)


class ReleaseStep(Protocol):
    def __call__(self, *arguments: object) -> None: ...


class CallRecorder:
    def __init__(self) -> None:
        self.actions: list[str] = []

    def build_step(self, action: str, failure: Exception | None = None) -> ReleaseStep:
        def run_step(*arguments: object) -> None:
            self.actions.append(action)
            if failure is not None:
                raise failure

        return run_step


def install_steps(
    monkeypatch: pytest.MonkeyPatch,
    recorder: CallRecorder,
    failing_action: str | None = None,
) -> None:
    def pick_failure(action: str) -> Exception | None:
        return RuntimeError("step failed") if action == failing_action else None

    monkeypatch.setattr(
        shutdown,
        "flush_trace_recorder",
        recorder.build_step(RELEASE_ACTIONS[0], pick_failure(RELEASE_ACTIONS[0])),
    )
    monkeypatch.setattr(
        shutdown,
        "clear_trace_recorder_cache",
        recorder.build_step(RELEASE_ACTIONS[1], pick_failure(RELEASE_ACTIONS[1])),
    )
    monkeypatch.setattr(
        shutdown,
        "close_rag_resources",
        recorder.build_step(RELEASE_ACTIONS[2], pick_failure(RELEASE_ACTIONS[2])),
    )


def build_stub_app(release_resources: Callable[[], None]) -> FastAPI:
    readiness = build_ready_readiness(
        StubAnswerService(build_stub_response(AnswerStatus.ABSTAINED))
    )
    return assemble_api_app(
        readiness,
        RequestContextFactory(NoopTraceRecorder()),
        NoSessionStore(),
        release_resources,
    )


def test_release_service_resources_runs_every_step_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = CallRecorder()
    install_steps(monkeypatch, recorder)
    release_service_resources(Settings())
    assert recorder.actions == list(RELEASE_ACTIONS)


@pytest.mark.parametrize("failing_action", RELEASE_ACTIONS)
def test_release_service_resources_runs_the_other_steps_when_one_fails(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failing_action: str,
) -> None:
    recorder = CallRecorder()
    install_steps(monkeypatch, recorder, failing_action)
    caplog.set_level(logging.WARNING)
    release_service_resources(Settings())
    assert recorder.actions == list(RELEASE_ACTIONS)
    assert f"action={failing_action} error=RuntimeError" in caplog.text


def test_release_service_resources_logs_each_finished_step(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    install_steps(monkeypatch, CallRecorder())
    caplog.set_level(logging.INFO)
    release_service_resources(Settings())
    for action in RELEASE_ACTIONS:
        assert f"종료 정리 완료 action={action}" in caplog.text


def test_release_service_resources_is_safe_to_run_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = CallRecorder()
    install_steps(monkeypatch, recorder)
    release_service_resources(Settings())
    release_service_resources(Settings())
    assert recorder.actions == list(RELEASE_ACTIONS) * 2


def test_the_app_releases_resources_when_the_server_stops_and_not_before() -> None:
    release_calls: list[str] = []
    app = build_stub_app(lambda: release_calls.append("released"))
    with TestClient(app):
        assert release_calls == []
    assert release_calls == ["released"]


def test_the_app_without_a_release_callback_starts_and_stops() -> None:
    with TestClient(build_stub_app(lambda: None)) as client:
        assert adapt_test_client(client).get("/health").status_code == HTTPStatus.OK


def test_create_api_app_hands_its_settings_to_the_release_step(
    indexed_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    received_settings: list[Settings] = []
    monkeypatch.setattr(factory, "release_service_resources", received_settings.append)
    with TestClient(create_api_app(indexed_settings)):
        assert received_settings == []
    assert received_settings == [indexed_settings]


def test_stopping_the_app_closes_the_session_database_and_the_next_app_builds_a_new_one(
    indexed_settings: Settings, fake_session_database: FakeSessionDatabase
) -> None:
    settings = enable_postgres_session_store(indexed_settings)
    for expected_close_count in (1, 2):
        with TestClient(create_api_app(settings)):
            assert fake_session_database.close_count == expected_close_count - 1
        assert fake_session_database.close_count == expected_close_count
    assert len(fake_session_database.pool_requests) == len((1, 2))
