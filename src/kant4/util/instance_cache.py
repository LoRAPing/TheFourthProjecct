import threading
from collections.abc import Callable


class InstanceCache[KeyT, InstanceT]:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._instances: dict[KeyT, InstanceT] = {}

    def find_or_build_instance(
        self, key: KeyT, build_instance: Callable[[], InstanceT]
    ) -> InstanceT:
        with self._lock:
            cached_instance = self._instances.get(key)
            if cached_instance is not None:
                return cached_instance
            instance = build_instance()
            self._instances[key] = instance
            return instance

    def find_instance(self, key: KeyT) -> InstanceT | None:
        with self._lock:
            return self._instances.get(key)

    def take_instances(self) -> list[InstanceT]:
        with self._lock:
            taken_instances = list(self._instances.values())
            self._instances.clear()
            return taken_instances

    def clear_instances(self) -> None:
        with self._lock:
            self._instances.clear()
