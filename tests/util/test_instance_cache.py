import threading

import pytest

from kant4.util import InstanceCache

FIRST_KEY = "first"
SECOND_KEY = "second"
CONCURRENT_CALLS = 8
TWO_BUILDS = 2


class BuildCounter:
    def __init__(self) -> None:
        self.build_count = 0

    def build_object(self) -> object:
        self.build_count += 1
        return object()


def test_same_key_returns_the_instance_built_the_first_time() -> None:
    cache: InstanceCache[str, object] = InstanceCache()
    counter = BuildCounter()
    first_instance = cache.find_or_build_instance(FIRST_KEY, counter.build_object)
    second_instance = cache.find_or_build_instance(FIRST_KEY, counter.build_object)
    assert first_instance is second_instance
    assert counter.build_count == 1


def test_different_keys_build_different_instances() -> None:
    cache: InstanceCache[str, object] = InstanceCache()
    counter = BuildCounter()
    first_instance = cache.find_or_build_instance(FIRST_KEY, counter.build_object)
    second_instance = cache.find_or_build_instance(SECOND_KEY, counter.build_object)
    assert first_instance is not second_instance
    assert counter.build_count == TWO_BUILDS


def test_clear_instances_makes_the_next_lookup_build_again() -> None:
    cache: InstanceCache[str, object] = InstanceCache()
    counter = BuildCounter()
    first_instance = cache.find_or_build_instance(FIRST_KEY, counter.build_object)
    cache.clear_instances()
    rebuilt_instance = cache.find_or_build_instance(FIRST_KEY, counter.build_object)
    assert rebuilt_instance is not first_instance
    assert counter.build_count == TWO_BUILDS


def test_failed_build_reaches_the_caller_and_is_not_cached() -> None:
    cache: InstanceCache[str, object] = InstanceCache()
    counter = BuildCounter()

    def fail_to_build() -> object:
        raise ValueError("build failed")

    with pytest.raises(ValueError, match="build failed"):
        cache.find_or_build_instance(FIRST_KEY, fail_to_build)
    built_instance = cache.find_or_build_instance(FIRST_KEY, counter.build_object)
    assert counter.build_count == 1
    assert cache.find_or_build_instance(FIRST_KEY, counter.build_object) is (
        built_instance
    )


def test_concurrent_lookups_of_one_key_build_a_single_instance() -> None:
    cache: InstanceCache[str, object] = InstanceCache()
    counter = BuildCounter()
    instances: list[object] = []
    barrier = threading.Barrier(CONCURRENT_CALLS)

    def find_instance_together() -> None:
        barrier.wait()
        instances.append(cache.find_or_build_instance(FIRST_KEY, counter.build_object))

    threads = [
        threading.Thread(target=find_instance_together) for _ in range(CONCURRENT_CALLS)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert counter.build_count == 1
    assert len({id(instance) for instance in instances}) == 1
