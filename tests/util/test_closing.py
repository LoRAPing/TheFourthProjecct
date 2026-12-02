import pytest

from kant4.util import (
    Closable,
    GuardedCaller,
    InstanceCache,
    ResourceRegistry,
    close_every_resource,
)

FIRST_KEY = "first"
SECOND_KEY = "second"


class CountingResource:
    def __init__(self, failure: Exception | None = None) -> None:
        self.close_count = 0
        self._failure = failure

    def close(self) -> None:
        self.close_count += 1
        if self._failure is not None:
            raise self._failure


class NotClosable:
    pass


def test_close_every_resource_closes_each_closable_once() -> None:
    first, second = CountingResource(), CountingResource()
    close_every_resource([first, second])
    assert (first.close_count, second.close_count) == (1, 1)


def test_close_every_resource_skips_objects_without_close() -> None:
    resource = CountingResource()
    close_every_resource([NotClosable(), resource])
    assert resource.close_count == 1


def test_close_every_resource_closes_the_rest_after_a_failure_and_raises_it() -> None:
    failure = RuntimeError("close failed")
    failing, healthy = CountingResource(failure), CountingResource()
    with pytest.raises(RuntimeError) as raised:
        close_every_resource([failing, healthy])
    assert raised.value is failure
    assert (failing.close_count, healthy.close_count) == (1, 1)


def test_closable_matches_objects_with_a_close_method() -> None:
    assert isinstance(CountingResource(), Closable)
    assert not isinstance(NotClosable(), Closable)


def test_registry_hands_out_every_added_resource_once() -> None:
    registry: ResourceRegistry[str] = ResourceRegistry()
    registry.add_resource(FIRST_KEY)
    registry.add_resource(SECOND_KEY)
    assert registry.take_resources() == [FIRST_KEY, SECOND_KEY]
    assert registry.take_resources() == []


def test_instance_cache_take_instances_returns_and_forgets_them() -> None:
    cache: InstanceCache[str, object] = InstanceCache()
    first_instance = cache.find_or_build_instance(FIRST_KEY, object)
    assert cache.take_instances() == [first_instance]
    assert cache.take_instances() == []
    assert cache.find_instance(FIRST_KEY) is None


def test_instance_cache_find_instance_returns_a_built_instance_without_building() -> (
    None
):
    cache: InstanceCache[str, object] = InstanceCache()
    assert cache.find_instance(FIRST_KEY) is None
    built_instance = cache.find_or_build_instance(FIRST_KEY, object)
    assert cache.find_instance(FIRST_KEY) is built_instance


def test_guarded_caller_close_is_safe_to_call_twice() -> None:
    caller = GuardedCaller(1.0, 1.0, ())
    assert caller.call(lambda: FIRST_KEY) == FIRST_KEY
    caller.close()
    caller.close()
