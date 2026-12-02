import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

DEFAULT_COOLDOWN_SECONDS = 5.0
DEFAULT_MAX_WORKERS = 4


class GuardOpenError(Exception):
    pass


class GuardedCaller:
    def __init__(
        self,
        deadline_seconds: float,
        cooldown_seconds: float,
        outage_errors: tuple[type[BaseException], ...],
        read_clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._deadline_seconds = deadline_seconds
        self._cooldown_seconds = cooldown_seconds
        self._outage_errors: tuple[type[BaseException], ...] = (
            *outage_errors,
            TimeoutError,
        )
        self._read_clock = read_clock
        self._executor = ThreadPoolExecutor(max_workers=DEFAULT_MAX_WORKERS)
        self._lock = threading.Lock()
        self._cooldown_ends_at: float | None = None

    def call[ResultT](self, function: Callable[[], ResultT]) -> ResultT:
        if self._is_cooling_down():
            raise GuardOpenError("직전 호출이 실패해 잠시 호출하지 않는다")
        future = self._executor.submit(function)
        try:
            result = future.result(timeout=self._deadline_seconds)
        except self._outage_errors:
            future.cancel()
            self._start_cooldown()
            raise
        self._end_cooldown()
        return result

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _is_cooling_down(self) -> bool:
        with self._lock:
            return (
                self._cooldown_ends_at is not None
                and self._read_clock() < self._cooldown_ends_at
            )

    def _start_cooldown(self) -> None:
        with self._lock:
            self._cooldown_ends_at = self._read_clock() + self._cooldown_seconds

    def _end_cooldown(self) -> None:
        with self._lock:
            self._cooldown_ends_at = None
