from collections.abc import Collection, Mapping
from dataclasses import dataclass, field

from pydantic import JsonValue

from kant4.observability.trace_client import ObservationUpdate, TraceObservation

CREATE_TRACE_ID_OPERATION = "create_trace_id"
START_ROOT_SPAN_OPERATION = "start_root_span"
START_CHILD_SPAN_OPERATION = "start_child_span"
START_CHILD_GENERATION_OPERATION = "start_child_generation"
UPDATE_OBSERVATION_OPERATION = "update_observation"
END_OBSERVATION_OPERATION = "end_observation"
FLUSH_TRACES_OPERATION = "flush_traces"

ROOT_SPAN_KIND = "root_span"
CHILD_SPAN_KIND = "child_span"
CHILD_GENERATION_KIND = "child_generation"

FAKE_FAILURE_MESSAGE = "fake trace client failure"


@dataclass
class RecordedObservation:
    kind: str
    name: str
    input_value: JsonValue
    metadata: Mapping[str, JsonValue]
    parent: "RecordedObservation | None" = None
    updates: list[ObservationUpdate] = field(default_factory=list[ObservationUpdate])
    end_count: int = 0


class FakeTraceObservation:
    def __init__(self, client: "FakeTraceClient", record: RecordedObservation) -> None:
        self._client = client
        self.record = record

    def start_child_span(
        self, name: str, input_value: JsonValue, metadata: Mapping[str, JsonValue]
    ) -> TraceObservation:
        self._client.raise_if_failing(START_CHILD_SPAN_OPERATION)
        return self._client.add_observation(
            CHILD_SPAN_KIND, name, input_value, metadata, self.record
        )

    def start_child_generation(
        self, name: str, input_value: JsonValue, metadata: Mapping[str, JsonValue]
    ) -> TraceObservation:
        self._client.raise_if_failing(START_CHILD_GENERATION_OPERATION)
        return self._client.add_observation(
            CHILD_GENERATION_KIND, name, input_value, metadata, self.record
        )

    def update_observation(self, update: ObservationUpdate) -> None:
        self._client.raise_if_failing(UPDATE_OBSERVATION_OPERATION)
        self.record.updates.append(update)

    def end_observation(self) -> None:
        self.record.end_count += 1
        self._client.raise_if_failing(END_OBSERVATION_OPERATION)


class FakeTraceClient:
    def __init__(self, failing_operations: Collection[str] = ()) -> None:
        self.failing_operations: set[str] = set(failing_operations)
        self.observations: list[RecordedObservation] = []
        self.seeds: list[str] = []
        self.flush_count = 0

    def create_trace_id(self, seed: str) -> str:
        self.raise_if_failing(CREATE_TRACE_ID_OPERATION)
        self.seeds.append(seed)
        return f"trace-{seed}"

    def start_root_span(
        self,
        trace_id: str,
        name: str,
        input_value: JsonValue,
        metadata: Mapping[str, JsonValue],
    ) -> TraceObservation:
        self.raise_if_failing(START_ROOT_SPAN_OPERATION)
        return self.add_observation(ROOT_SPAN_KIND, name, input_value, metadata, None)

    def flush_traces(self) -> None:
        self.raise_if_failing(FLUSH_TRACES_OPERATION)
        self.flush_count += 1

    def raise_if_failing(self, operation: str) -> None:
        if operation in self.failing_operations:
            raise RuntimeError(FAKE_FAILURE_MESSAGE)

    def add_observation(
        self,
        kind: str,
        name: str,
        input_value: JsonValue,
        metadata: Mapping[str, JsonValue],
        parent: RecordedObservation | None,
    ) -> FakeTraceObservation:
        record = RecordedObservation(kind, name, input_value, metadata, parent)
        self.observations.append(record)
        return FakeTraceObservation(self, record)

    def find_observation(self, name: str) -> RecordedObservation:
        return next(record for record in self.observations if record.name == name)


@dataclass
class SdkCall:
    method: str
    arguments: dict[str, object]


class FakeSdkSpan:
    def __init__(self, calls: list[SdkCall], label: str) -> None:
        self.calls = calls
        self.label = label

    def start_observation(self, **arguments: object) -> "FakeSdkSpan":
        self.calls.append(SdkCall(f"{self.label}.start_observation", arguments))
        return FakeSdkSpan(self.calls, f"{self.label}/{arguments['name']}")

    def update(self, **arguments: object) -> "FakeSdkSpan":
        self.calls.append(SdkCall(f"{self.label}.update", arguments))
        return self

    def end(self) -> "FakeSdkSpan":
        self.calls.append(SdkCall(f"{self.label}.end", {}))
        return self


class FakeLangfuse:
    def __init__(self, init_arguments: dict[str, object]) -> None:
        self.init_arguments = init_arguments
        self.calls: list[SdkCall] = []

    def create_trace_id(self, *, seed: str) -> str:
        self.calls.append(SdkCall("create_trace_id", {"seed": seed}))
        return f"sdk-trace-{seed}"

    def start_observation(self, **arguments: object) -> FakeSdkSpan:
        self.calls.append(SdkCall("start_observation", arguments))
        return FakeSdkSpan(self.calls, f"root/{arguments['name']}")

    def flush(self) -> None:
        self.calls.append(SdkCall("flush", {}))


class FakeLangfuseHub:
    def __init__(self) -> None:
        self.clients: list[FakeLangfuse] = []
        self.creation_attempts = 0
        self.creation_error: Exception | None = None

    def create_client(self, **init_arguments: object) -> FakeLangfuse:
        self.creation_attempts += 1
        if self.creation_error is not None:
            raise self.creation_error
        client = FakeLangfuse(init_arguments)
        self.clients.append(client)
        return client
