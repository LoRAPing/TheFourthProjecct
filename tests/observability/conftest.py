from collections.abc import Iterator

import pytest

from kant4.observability import clear_trace_recorder_cache


@pytest.fixture(autouse=True)
def isolate_trace_recorder_cache() -> Iterator[None]:
    clear_trace_recorder_cache()
    yield
    clear_trace_recorder_cache()
