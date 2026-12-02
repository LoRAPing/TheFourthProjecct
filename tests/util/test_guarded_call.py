import threading
from collections.abc import Callable

import pytest

from kant4.util import GuardedCaller, GuardOpenError

DEADLINE_SECONDS = 0.05
COOLDOWN_SECONDS = 5.0
RESULT_VALUE = 42
WAIT_LIMIT_SECONDS = 5.0


class OutageError(Exception):
    pass


class OtherError(Exception):
    pass


class ManualClock:
    def __init__(self) -> None:
        self.now = 100.0

    def read_time(self) -> float:
        return self.now


class CallRecorder:
    def __init__(self, failure: Exception | None = None) -> None:
        self.failure = failure
        self.call_count = 0

    def run(self) -> int:
        self.call_count += 1
        if self.failure is not None:
            raise self.failure
        return RESULT_VALUE


def build_guarded_caller(clock: ManualClock) -> GuardedCaller:
    return GuardedCaller(
        DEADLINE_SECONDS, COOLDOWN_SECONDS, (OutageError,), clock.read_time
    )


def test_result_of_the_function_is_returned() -> None:
    guarded_caller = build_guarded_caller(ManualClock())
    assert guarded_caller.call(CallRecorder().run) == RESULT_VALUE


def test_function_runs_outside_the_calling_thread() -> None:
    guarded_caller = build_guarded_caller(ManualClock())
    thread_ids = [guarded_caller.call(threading.get_ident)]
    assert thread_ids != [threading.get_ident()]


def test_outage_error_is_re_raised_and_starts_the_cooldown() -> None:
    guarded_caller = build_guarded_caller(ManualClock())
    failing_recorder = CallRecorder(OutageError("down"))
    with pytest.raises(OutageError):
        guarded_caller.call(failing_recorder.run)
    with pytest.raises(GuardOpenError):
        guarded_caller.call(failing_recorder.run)
    assert failing_recorder.call_count == 1


def test_calls_during_the_cooldown_do_not_run_the_function() -> None:
    clock = ManualClock()
    guarded_caller = build_guarded_caller(clock)
    with pytest.raises(OutageError):
        guarded_caller.call(CallRecorder(OutageError("down")).run)
    recorder = CallRecorder()
    clock.now += COOLDOWN_SECONDS - 0.1
    with pytest.raises(GuardOpenError):
        guarded_caller.call(recorder.run)
    assert recorder.call_count == 0


def test_function_runs_again_when_the_cooldown_is_over() -> None:
    clock = ManualClock()
    guarded_caller = build_guarded_caller(clock)
    with pytest.raises(OutageError):
        guarded_caller.call(CallRecorder(OutageError("down")).run)
    clock.now += COOLDOWN_SECONDS
    assert guarded_caller.call(CallRecorder().run) == RESULT_VALUE


def test_failure_after_the_cooldown_starts_a_new_cooldown() -> None:
    clock = ManualClock()
    guarded_caller = build_guarded_caller(clock)
    with pytest.raises(OutageError):
        guarded_caller.call(CallRecorder(OutageError("down")).run)
    clock.now += COOLDOWN_SECONDS
    with pytest.raises(OutageError):
        guarded_caller.call(CallRecorder(OutageError("still down")).run)
    with pytest.raises(GuardOpenError):
        guarded_caller.call(CallRecorder().run)


def test_error_that_is_not_an_outage_does_not_start_the_cooldown() -> None:
    guarded_caller = build_guarded_caller(ManualClock())
    with pytest.raises(OtherError):
        guarded_caller.call(CallRecorder(OtherError("bad data")).run)
    assert guarded_caller.call(CallRecorder().run) == RESULT_VALUE


def test_call_that_outlasts_the_deadline_raises_a_timeout_and_starts_the_cooldown() -> (
    None
):
    guarded_caller = build_guarded_caller(ManualClock())
    release_function = threading.Event()

    def wait_for_release() -> int:
        release_function.wait(WAIT_LIMIT_SECONDS)
        return RESULT_VALUE

    try:
        with pytest.raises(TimeoutError):
            guarded_caller.call(wait_for_release)
        with pytest.raises(GuardOpenError):
            guarded_caller.call(CallRecorder().run)
    finally:
        release_function.set()


def test_queued_call_that_timed_out_is_cancelled_and_never_runs() -> None:
    release = threading.Event()
    caller = GuardedCaller(DEADLINE_SECONDS, 0.0, (OutageError,))
    blocked_count = 4
    started = threading.Barrier(blocked_count + 1)

    def block_worker() -> int:
        started.wait(WAIT_LIMIT_SECONDS)
        release.wait(WAIT_LIMIT_SECONDS)
        return RESULT_VALUE

    blockers = [
        threading.Thread(target=lambda: swallow_timeout(caller, block_worker))
        for _ in range(blocked_count)
    ]
    for blocker in blockers:
        blocker.start()
    started.wait(WAIT_LIMIT_SECONDS)
    queued_call = CallRecorder()
    with pytest.raises(TimeoutError):
        caller.call(queued_call.run)
    release.set()
    for blocker in blockers:
        blocker.join(WAIT_LIMIT_SECONDS)
    caller.call(lambda: RESULT_VALUE)
    assert queued_call.call_count == 0


def swallow_timeout(caller: GuardedCaller, function: Callable[[], int]) -> None:
    try:
        caller.call(function)
    except TimeoutError:
        return
