import threading
from collections.abc import Iterable
from contextlib import ExitStack
from typing import Protocol, runtime_checkable


@runtime_checkable
class Closable(Protocol):
    def close(self) -> None: ...


def close_every_resource(resources: Iterable[object]) -> None:
    with ExitStack() as close_stack:
        for resource in resources:
            if isinstance(resource, Closable):
                close_stack.callback(resource.close)


class ResourceRegistry[ResourceT]:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._resources: list[ResourceT] = []

    def add_resource(self, resource: ResourceT) -> None:
        with self._lock:
            self._resources.append(resource)

    def take_resources(self) -> list[ResourceT]:
        with self._lock:
            taken_resources = self._resources
            self._resources = []
            return taken_resources
