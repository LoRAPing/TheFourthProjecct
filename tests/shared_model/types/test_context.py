import pytest
from pydantic import ValidationError

from kant4.shared_model.types import RequestContext


def test_request_context_defaults_trace_id_to_none() -> None:
    assert RequestContext(request_id="request-1").trace_id is None


def test_request_context_rejects_empty_request_id() -> None:
    with pytest.raises(ValidationError):
        RequestContext(request_id="")


def test_request_context_keeps_trace_id() -> None:
    context = RequestContext(request_id="request-1", trace_id="trace-1")
    assert context.trace_id == "trace-1"
