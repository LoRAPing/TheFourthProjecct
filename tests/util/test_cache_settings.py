import pytest
from pydantic import SecretStr, ValidationError

from kant4.util import CacheSettings, Settings, SettingsError, load_settings
from kant4.util.environment import EnvironmentReader
from kant4.util.secret_masking import collect_secret_values, mask_secret_values

REDIS_CREDENTIAL = "p@ss/redis"
ENCODED_REDIS_CREDENTIAL = "p%40ss%2Fredis"
REDIS_URL = "redis://redis:6379/0"
REDIS_URL_WITH_CREDENTIAL = f"redis://default:{ENCODED_REDIS_CREDENTIAL}@redis:6379/0"
DEFAULT_TTL_SECONDS = 3600
DEFAULT_TIMEOUT_SECONDS = 0.5
SAMPLE_TTL_SECONDS = 120
SAMPLE_TIMEOUT_SECONDS = 0.25


def test_cache_settings_default_to_everything_off_with_a_short_timeout() -> None:
    cache_settings = Settings().cache
    assert cache_settings.redis_url is None
    assert cache_settings.answer_cache_enabled is False
    assert cache_settings.session_cache_enabled is False
    assert cache_settings.answer_cache_ttl_seconds == DEFAULT_TTL_SECONDS
    assert cache_settings.session_cache_ttl_seconds == DEFAULT_TTL_SECONDS
    assert cache_settings.redis_timeout_seconds == DEFAULT_TIMEOUT_SECONDS


@pytest.mark.parametrize("ttl_seconds", [0, -1])
def test_cache_settings_reject_a_ttl_below_one(ttl_seconds: int) -> None:
    with pytest.raises(ValidationError):
        CacheSettings(answer_cache_ttl_seconds=ttl_seconds)
    with pytest.raises(ValidationError):
        CacheSettings(session_cache_ttl_seconds=ttl_seconds)


@pytest.mark.parametrize("timeout_seconds", [0.0, -0.5])
def test_cache_settings_reject_a_non_positive_timeout(timeout_seconds: float) -> None:
    with pytest.raises(ValidationError):
        CacheSettings(redis_timeout_seconds=timeout_seconds)


def test_cache_settings_hide_the_redis_address_in_repr_and_dump() -> None:
    settings = Settings(
        cache=CacheSettings(redis_url=SecretStr(REDIS_URL_WITH_CREDENTIAL))
    )
    assert ENCODED_REDIS_CREDENTIAL not in repr(settings)
    assert ENCODED_REDIS_CREDENTIAL not in str(settings.model_dump())


def test_load_settings_defaults_to_caches_off_without_a_redis_address() -> None:
    cache_settings = load_settings({}).cache
    assert cache_settings == CacheSettings()


def test_load_settings_reads_every_cache_variable() -> None:
    cache_settings = load_settings(
        {
            "REDIS_URL": REDIS_URL,
            "CACHE_ENABLED": "true",
            "CACHE_TTL_SECONDS": str(SAMPLE_TTL_SECONDS),
            "SESSION_CACHE_ENABLED": "yes",
            "SESSION_CACHE_TTL_SECONDS": str(SAMPLE_TTL_SECONDS + 1),
            "REDIS_TIMEOUT_SECONDS": str(SAMPLE_TIMEOUT_SECONDS),
        }
    ).cache
    assert cache_settings.redis_url is not None
    assert cache_settings.redis_url.get_secret_value() == REDIS_URL
    assert cache_settings.answer_cache_enabled is True
    assert cache_settings.session_cache_enabled is True
    assert cache_settings.answer_cache_ttl_seconds == SAMPLE_TTL_SECONDS
    assert cache_settings.session_cache_ttl_seconds == SAMPLE_TTL_SECONDS + 1
    assert cache_settings.redis_timeout_seconds == SAMPLE_TIMEOUT_SECONDS


@pytest.mark.parametrize(
    "environ",
    [{"CACHE_ENABLED": "true"}, {"SESSION_CACHE_ENABLED": "true"}],
    ids=["answer-cache", "session-cache"],
)
def test_load_settings_requires_the_redis_address_when_a_cache_is_on(
    environ: dict[str, str],
) -> None:
    with pytest.raises(SettingsError) as raised:
        load_settings(environ)
    assert "REDIS_URL" in str(raised.value)


@pytest.mark.parametrize(
    ("environ", "variable_name"),
    [
        ({"REDIS_URL": "http://redis:6379"}, "REDIS_URL"),
        ({"REDIS_URL": "redis-host:6379"}, "REDIS_URL"),
        ({"CACHE_TTL_SECONDS": "0"}, "CACHE_TTL_SECONDS"),
        ({"CACHE_TTL_SECONDS": "soon"}, "CACHE_TTL_SECONDS"),
        ({"SESSION_CACHE_TTL_SECONDS": "-1"}, "SESSION_CACHE_TTL_SECONDS"),
        ({"REDIS_TIMEOUT_SECONDS": "0"}, "REDIS_TIMEOUT_SECONDS"),
        ({"REDIS_TIMEOUT_SECONDS": "-1"}, "REDIS_TIMEOUT_SECONDS"),
        ({"CACHE_ENABLED": "maybe"}, "CACHE_ENABLED"),
    ],
)
def test_load_settings_names_the_cache_variable_that_is_wrong(
    environ: dict[str, str], variable_name: str
) -> None:
    with pytest.raises(SettingsError) as raised:
        load_settings(environ)
    assert variable_name in str(raised.value)


def test_load_settings_error_for_the_redis_address_does_not_contain_the_value() -> None:
    with pytest.raises(SettingsError) as raised:
        load_settings({"REDIS_URL": f"http://default:{ENCODED_REDIS_CREDENTIAL}@redis"})
    assert ENCODED_REDIS_CREDENTIAL not in str(raised.value)


def test_redis_address_reader_accepts_both_redis_schemes() -> None:
    reader = EnvironmentReader({"A": "rediss://redis:6380/1"})
    address = reader.read_redis_url("A")
    assert address is not None
    assert address.get_secret_value() == "rediss://redis:6380/1"


def test_collect_secret_values_includes_the_redis_address_and_its_password() -> None:
    settings = Settings(
        cache=CacheSettings(redis_url=SecretStr(REDIS_URL_WITH_CREDENTIAL))
    )
    collected_values = collect_secret_values(settings)
    assert REDIS_URL_WITH_CREDENTIAL in collected_values
    assert ENCODED_REDIS_CREDENTIAL in collected_values
    assert REDIS_CREDENTIAL in collected_values


def test_collect_secret_values_holds_only_the_address_when_it_has_no_password() -> None:
    settings = Settings(cache=CacheSettings(redis_url=SecretStr(REDIS_URL)))
    assert collect_secret_values(settings) == (REDIS_URL,)


def test_redis_password_is_masked_in_a_url_inside_text() -> None:
    masked_text = mask_secret_values(f"connect {REDIS_URL_WITH_CREDENTIAL} failed")
    assert ENCODED_REDIS_CREDENTIAL not in masked_text
