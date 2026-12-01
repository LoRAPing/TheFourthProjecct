from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

from pydantic import JsonValue

ObservationLevel = Literal["DEFAULT", "WARNING", "ERROR"]


@dataclass(frozen=True)
class ObservationUpdate:
    output: JsonValue = None
    metadata: Mapping[str, JsonValue] | None = None
    level: ObservationLevel | None = None
    status_message: str | None = None
    model: str | None = None
    usage_details: Mapping[str, int] | None = None


class TraceObservation(Protocol):
    def start_child_span(
        self, name: str, input_value: JsonValue, metadata: Mapping[str, JsonValue]
    ) -> "TraceObservation": ...

    def start_child_generation(
        self, name: str, input_value: JsonValue, metadata: Mapping[str, JsonValue]
    ) -> "TraceObservation": ...

    def update_observation(self, update: ObservationUpdate) -> None: ...

    def end_observation(self) -> None: ...


class TraceClient(Protocol):
    def create_trace_id(self, seed: str) -> str: ...

    def start_root_span(
        self,
        trace_id: str,
        name: str,
        input_value: JsonValue,
        metadata: Mapping[str, JsonValue],
    ) -> TraceObservation: ...

    def flush_traces(self) -> None: ...
