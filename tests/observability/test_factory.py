import logging
import sys

import pytest
from langfuse import MaskOtelSpansResult
from pydantic import SecretStr

from kant4.observability import (
    LangfuseClientInitializationError,
    LangfuseTraceRecorder,
    NoopTraceRecorder,
    clear_trace_recorder_cache,
    create_trace_recorder,
)
from kant4.observability.factory import CREATE_CLIENT_ACTION
from kant4.shared_model.interfaces import TraceRecorder
from kant4.util import ObservabilitySettings, Settings
from tests.observability.builders import (
    build_masking_params,
    find_only_patch,
    read_logged_error,
)
from tests.observability.conformance import assert_trace_recorder_conforms
from tests.observability.fakes import FakeLangfuseHub
from tests.shared_model.factories import build_query_meta

FACTORY_LOGGER_NAME = "kant4.observability.factory"
LANGFUSE_SDK_MODULE_NAME = "kant4.observability.langfuse_sdk"
PUBLIC_KEY = "public-value-for-tests"
PRIVATE_KEY = "private-value-for-tests"
ENDPOINT_CREDENTIAL = "endpoint-token-for-tests"
DEFAULT_HOST = "https://trace.invalid"
OTHER_HOST = "https://other.invalid"
TWO_ATTEMPTS = 2


def build_enabled_settings(host: str = DEFAULT_HOST) -> Settings:
    observability = ObservabilitySettings(
        enabled=True,
        public_key=SecretStr(PUBLIC_KEY),
        secret_key=SecretStr(PRIVATE_KEY),
        host=host,
    )
    return Settings(observability=observability)


def find_factory_warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.name == FACTORY_LOGGER_NAME and record.levelno == logging.WARNING
    ]


def assert_falls_back_to_noop_with_warning(
    settings: Settings, caplog: pytest.LogCaptureFixture
) -> logging.LogRecord:
    caplog.set_level(logging.WARNING)
    recorder = create_trace_recorder(settings)
    assert isinstance(recorder, NoopTraceRecorder)
    warnings = find_factory_warnings(caplog)
    assert len(warnings) == 1
    assert CREATE_CLIENT_ACTION in warnings[0].getMessage()
    assert LangfuseClientInitializationError.__name__ in warnings[0].getMessage()
    assert isinstance(read_logged_error(warnings[0]), LangfuseClientInitializationError)
    for secret_text in (PUBLIC_KEY, PRIVATE_KEY, ENDPOINT_CREDENTIAL):
        assert secret_text not in caplog.text
    return warnings[0]


def test_create_trace_recorder_returns_noop_recorder_for_default_settings() -> None:
    recorder = create_trace_recorder(Settings())
    assert isinstance(recorder, TraceRecorder)
    assert isinstance(recorder, NoopTraceRecorder)


def test_create_trace_recorder_builds_recorder_conforming_to_contract() -> None:
    assert_trace_recorder_conforms(create_trace_recorder(Settings()))


def test_create_trace_recorder_returns_noop_recorder_when_observability_is_disabled(
    fake_langfuse_hub: FakeLangfuseHub,
) -> None:
    observability = ObservabilitySettings(
        enabled=False,
        public_key=SecretStr(PUBLIC_KEY),
        secret_key=SecretStr(PRIVATE_KEY),
        host=DEFAULT_HOST,
    )
    recorder = create_trace_recorder(Settings(observability=observability))
    assert isinstance(recorder, NoopTraceRecorder)
    assert fake_langfuse_hub.creation_attempts == 0


def test_create_trace_recorder_returns_langfuse_recorder_when_enabled(
    fake_langfuse_hub: FakeLangfuseHub,
) -> None:
    recorder = create_trace_recorder(build_enabled_settings())
    assert isinstance(recorder, LangfuseTraceRecorder)
    assert isinstance(recorder, TraceRecorder)
    assert fake_langfuse_hub.creation_attempts == 1


def test_create_trace_recorder_langfuse_recorder_conforms_to_contract(
    fake_langfuse_hub: FakeLangfuseHub,
) -> None:
    assert_trace_recorder_conforms(create_trace_recorder(build_enabled_settings()))
    assert fake_langfuse_hub.clients[0].calls


def test_create_trace_recorder_returns_same_instance_for_same_settings(
    fake_langfuse_hub: FakeLangfuseHub,
) -> None:
    first_recorder = create_trace_recorder(build_enabled_settings())
    second_recorder = create_trace_recorder(build_enabled_settings())
    assert first_recorder is second_recorder
    assert fake_langfuse_hub.creation_attempts == 1


def test_create_trace_recorder_returns_different_instance_for_different_host(
    fake_langfuse_hub: FakeLangfuseHub,
) -> None:
    first_recorder = create_trace_recorder(build_enabled_settings(DEFAULT_HOST))
    second_recorder = create_trace_recorder(build_enabled_settings(OTHER_HOST))
    assert first_recorder is not second_recorder
    assert fake_langfuse_hub.creation_attempts == TWO_ATTEMPTS


def test_create_trace_recorder_lets_one_call_close_a_trace_another_call_opened(
    fake_langfuse_hub: FakeLangfuseHub,
) -> None:
    opening_recorder = create_trace_recorder(build_enabled_settings())
    closing_recorder = create_trace_recorder(build_enabled_settings())
    trace_id = opening_recorder.open_request_trace("request-1", "질문")
    assert trace_id is not None
    assert isinstance(closing_recorder, LangfuseTraceRecorder)
    assert closing_recorder.count_open_traces() == 1
    closing_recorder.close_request_trace(trace_id, build_query_meta())
    assert closing_recorder.count_open_traces() == 0
    assert fake_langfuse_hub.clients[0].calls[-1].method == "root/qa-query.end"


def test_clear_trace_recorder_cache_makes_next_call_build_a_new_recorder(
    fake_langfuse_hub: FakeLangfuseHub,
) -> None:
    first_recorder = create_trace_recorder(build_enabled_settings())
    clear_trace_recorder_cache()
    second_recorder = create_trace_recorder(build_enabled_settings())
    assert first_recorder is not second_recorder
    assert fake_langfuse_hub.creation_attempts == TWO_ATTEMPTS


def test_create_trace_recorder_gives_masker_every_secret_value_in_settings(
    fake_langfuse_hub: FakeLangfuseHub,
) -> None:
    settings = build_enabled_settings()
    endpoint = settings.embedding.endpoint.model_copy(
        update={"api_token": SecretStr(ENDPOINT_CREDENTIAL)}
    )
    embedding = settings.embedding.model_copy(update={"endpoint": endpoint})
    create_trace_recorder(settings.model_copy(update={"embedding": embedding}))
    mask_hook = fake_langfuse_hub.clients[0].init_arguments["mask_otel_spans"]
    assert callable(mask_hook)
    params = build_masking_params(
        {"text": f"{ENDPOINT_CREDENTIAL} {PRIVATE_KEY} {PUBLIC_KEY}"}
    )
    result = mask_hook(params=params)
    assert isinstance(result, MaskOtelSpansResult)
    masked_text = str(find_only_patch(result).set_attributes["text"])
    for secret_text in (ENDPOINT_CREDENTIAL, PRIVATE_KEY, PUBLIC_KEY):
        assert secret_text not in masked_text


def test_create_trace_recorder_falls_back_to_noop_when_client_creation_fails(
    fake_langfuse_hub: FakeLangfuseHub, caplog: pytest.LogCaptureFixture
) -> None:
    fake_langfuse_hub.creation_error = RuntimeError("sdk refused to start")
    warning = assert_falls_back_to_noop_with_warning(build_enabled_settings(), caplog)
    assert isinstance(read_logged_error(warning).__cause__, RuntimeError)


def test_create_trace_recorder_retries_client_creation_after_a_failure(
    fake_langfuse_hub: FakeLangfuseHub,
) -> None:
    fake_langfuse_hub.creation_error = RuntimeError("sdk refused to start")
    assert isinstance(
        create_trace_recorder(build_enabled_settings()), NoopTraceRecorder
    )
    fake_langfuse_hub.creation_error = None
    assert isinstance(
        create_trace_recorder(build_enabled_settings()), LangfuseTraceRecorder
    )
    assert fake_langfuse_hub.creation_attempts == TWO_ATTEMPTS


def test_create_trace_recorder_falls_back_to_noop_when_keys_are_missing(
    fake_langfuse_hub: FakeLangfuseHub, caplog: pytest.LogCaptureFixture
) -> None:
    settings = Settings(
        observability=ObservabilitySettings(enabled=True, host=DEFAULT_HOST)
    )
    assert_falls_back_to_noop_with_warning(settings, caplog)
    assert fake_langfuse_hub.creation_attempts == 0


def test_create_trace_recorder_falls_back_to_noop_when_sdk_cannot_be_imported(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setitem(sys.modules, LANGFUSE_SDK_MODULE_NAME, None)
    warning = assert_falls_back_to_noop_with_warning(build_enabled_settings(), caplog)
    assert isinstance(read_logged_error(warning).__cause__, ImportError)
