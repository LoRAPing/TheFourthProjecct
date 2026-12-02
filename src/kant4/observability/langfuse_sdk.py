from collections.abc import Mapping, Sequence

from langfuse import (
    Langfuse,
    LangfuseGeneration,
    LangfuseSpan,
    MaskOtelSpansParams,
    MaskOtelSpansResult,
    OtelSpanIdentifier,
    OtelSpanPatch,
)
from pydantic import JsonValue

from kant4.observability.errors import LangfuseClientInitializationError
from kant4.observability.masking import TraceTextMasker
from kant4.observability.trace_client import (
    ObservationUpdate,
    TraceClient,
    TraceObservation,
)
from kant4.util import ObservabilitySettings

LANGFUSE_TIMEOUT_SECONDS = 5


class SpanAttributeMasker:
    def __init__(self, text_masker: TraceTextMasker) -> None:
        self._text_masker = text_masker

    def mask_span_attributes(
        self, *, params: MaskOtelSpansParams
    ) -> MaskOtelSpansResult:
        span_patches: dict[OtelSpanIdentifier, OtelSpanPatch | None] = {}
        for identifier, span in params.spans.items():
            masked_attributes = self._collect_masked_text_attributes(span.attributes)
            if masked_attributes:
                span_patches[identifier] = OtelSpanPatch(
                    set_attributes=masked_attributes
                )
        return MaskOtelSpansResult(span_patches=span_patches)

    def _collect_masked_text_attributes(
        self, attributes: Mapping[str, object]
    ) -> dict[str, str]:
        masked_attributes: dict[str, str] = {}
        for name, value in attributes.items():
            if not isinstance(value, str):
                continue
            masked_value = self._text_masker.mask_text(value)
            if masked_value != value:
                masked_attributes[name] = masked_value
        return masked_attributes


class LangfuseSdkObservation:
    def __init__(self, observation: LangfuseSpan | LangfuseGeneration) -> None:
        self._observation = observation

    def start_child_span(
        self, name: str, input_value: JsonValue, metadata: Mapping[str, JsonValue]
    ) -> TraceObservation:
        child_span = self._observation.start_observation(
            name=name, as_type="span", input=input_value, metadata=dict(metadata)
        )
        return LangfuseSdkObservation(child_span)

    def start_child_generation(
        self, name: str, input_value: JsonValue, metadata: Mapping[str, JsonValue]
    ) -> TraceObservation:
        child_generation = self._observation.start_observation(
            name=name, as_type="generation", input=input_value, metadata=dict(metadata)
        )
        return LangfuseSdkObservation(child_generation)

    def update_observation(self, update: ObservationUpdate) -> None:
        self._observation.update(
            output=update.output,
            metadata=None if update.metadata is None else dict(update.metadata),
            level=update.level,
            status_message=update.status_message,
            model=update.model,
            usage_details=(
                None if update.usage_details is None else dict(update.usage_details)
            ),
        )

    def end_observation(self) -> None:
        self._observation.end()


class LangfuseSdkClient:
    def __init__(self, client: Langfuse) -> None:
        self._client = client

    def create_trace_id(self, seed: str) -> str:
        return self._client.create_trace_id(seed=seed)

    def start_root_span(
        self,
        trace_id: str,
        name: str,
        input_value: JsonValue,
        metadata: Mapping[str, JsonValue],
    ) -> TraceObservation:
        root_span = self._client.start_observation(
            trace_context={"trace_id": trace_id},
            name=name,
            as_type="span",
            input=input_value,
            metadata=dict(metadata),
        )
        return LangfuseSdkObservation(root_span)

    def flush_traces(self) -> None:
        self._client.flush()


def build_langfuse_trace_client(
    settings: ObservabilitySettings, secret_values: Sequence[str]
) -> TraceClient:
    if settings.public_key is None or settings.secret_key is None:
        raise LangfuseClientInitializationError(
            "Langfuse 공개 키 또는 비밀 키가 없다. "
            "LANGFUSE_PUBLIC_KEY · LANGFUSE_SECRET_KEY 설정을 확인한다"
        )
    masker = SpanAttributeMasker(TraceTextMasker(secret_values))
    client = Langfuse(
        public_key=settings.public_key.get_secret_value(),
        secret_key=settings.secret_key.get_secret_value(),
        base_url=settings.host,
        timeout=LANGFUSE_TIMEOUT_SECONDS,
        mask_otel_spans=masker.mask_span_attributes,
    )
    return LangfuseSdkClient(client)
