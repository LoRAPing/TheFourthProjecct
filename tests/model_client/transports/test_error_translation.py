import pytest

from kant4.model_client.transports import translate_transport_errors
from kant4.shared_model.errors import ModelCallError, ModelTimeoutError
from tests.model_client.failing_transports import LEAKY_FAILURE_MESSAGE

ROLE_LABEL = "테스트"


def test_translate_transport_errors_converts_timeout() -> None:
    with pytest.raises(ModelTimeoutError) as raised:
        with translate_transport_errors(ROLE_LABEL):
            raise TimeoutError(LEAKY_FAILURE_MESSAGE)
    assert isinstance(raised.value.__cause__, TimeoutError)


def test_translate_transport_errors_converts_connection_failure() -> None:
    with pytest.raises(ModelCallError) as raised:
        with translate_transport_errors(ROLE_LABEL):
            raise ConnectionError(LEAKY_FAILURE_MESSAGE)
    assert not isinstance(raised.value, ModelTimeoutError)


@pytest.mark.parametrize("error_class", [TimeoutError, ConnectionError])
def test_translate_transport_errors_hides_original_message(
    error_class: type[OSError],
) -> None:
    with pytest.raises(ModelCallError) as raised:
        with translate_transport_errors(ROLE_LABEL):
            raise error_class(LEAKY_FAILURE_MESSAGE)
    assert "leaky-value" not in raised.value.message
    assert ROLE_LABEL in raised.value.message


def test_translate_transport_errors_keeps_model_call_error_as_is() -> None:
    original_error = ModelCallError("원래 오류")
    with pytest.raises(ModelCallError) as raised:
        with translate_transport_errors(ROLE_LABEL):
            raise original_error
    assert raised.value is original_error


def test_translate_transport_errors_does_not_swallow_other_errors() -> None:
    with pytest.raises(ValueError, match="형식"):
        with translate_transport_errors(ROLE_LABEL):
            raise ValueError("형식 오류")


def test_translate_transport_errors_passes_through_without_error() -> None:
    with translate_transport_errors(ROLE_LABEL):
        result = 1 + 1
    assert result == 1 + 1
