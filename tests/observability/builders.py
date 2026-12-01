import logging

from langfuse import (
    MaskOtelSpansParams,
    MaskOtelSpansResult,
    OtelSpanData,
    OtelSpanIdentifier,
    OtelSpanPatch,
)
from langfuse.types import AttributeValue

TRACE_ID = "0" * 32
SPAN_ID = "1" * 16


def build_span_identifier() -> OtelSpanIdentifier:
    return OtelSpanIdentifier(trace_id=TRACE_ID, span_id=SPAN_ID)


def build_masking_params(attributes: dict[str, AttributeValue]) -> MaskOtelSpansParams:
    span_data = OtelSpanData(
        trace_id=TRACE_ID,
        span_id=SPAN_ID,
        parent_span_id=None,
        name="qa-query",
        instrumentation_scope_name="langfuse-sdk",
        instrumentation_scope_version=None,
        attributes=attributes,
        resource_attributes={},
    )
    return MaskOtelSpansParams(spans={build_span_identifier(): span_data})


def find_only_patch(result: MaskOtelSpansResult) -> OtelSpanPatch:
    patch = result.span_patches[build_span_identifier()]
    assert patch is not None
    return patch


def read_logged_error(record: logging.LogRecord) -> BaseException:
    assert record.exc_info is not None
    logged_error = record.exc_info[1]
    assert logged_error is not None
    return logged_error
