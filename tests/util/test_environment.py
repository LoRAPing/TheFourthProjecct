from enum import StrEnum

import pytest

from kant4.util import SettingsError
from kant4.util.environment import EnvironmentReader

DEFAULT_COUNT = 5
MINIMUM_COUNT = 1
MAXIMUM_COUNT = 10
DEFAULT_SECONDS = 30.0
PARSED_COUNT = 7
PARSED_SECONDS = 2.5
NEGATIVE_THRESHOLD = -0.25


class Color(StrEnum):
    RED = "red"
    BLUE = "blue"


def build_reader(**environ: str) -> EnvironmentReader:
    return EnvironmentReader(environ)


def test_read_text_returns_default_for_missing_or_blank_value() -> None:
    reader = build_reader(BLANK="   ")
    assert reader.read_text("MISSING", "기본") == "기본"
    assert reader.read_text("BLANK", "기본") == "기본"


def test_read_text_strips_surrounding_whitespace() -> None:
    assert build_reader(NAME="  model  ").read_text("NAME", "기본") == "model"


def test_read_exact_text_keeps_trailing_whitespace() -> None:
    assert build_reader(PREFIX="query: ").read_exact_text("PREFIX", "") == "query: "


def test_read_text_allowing_empty_returns_empty_string_for_empty_or_blank_value() -> (
    None
):
    reader = build_reader(EMPTY="", BLANK="   ")
    assert reader.read_text_allowing_empty("EMPTY", "기본") == ""
    assert reader.read_text_allowing_empty("BLANK", "기본") == ""


def test_read_text_allowing_empty_returns_default_only_for_missing_value() -> None:
    assert build_reader().read_text_allowing_empty("MISSING", "기본") == "기본"


def test_read_text_allowing_empty_keeps_trailing_whitespace() -> None:
    reader = build_reader(PREFIX="query: ")
    assert reader.read_text_allowing_empty("PREFIX", "") == "query: "


def test_read_optional_text_returns_none_for_blank_value() -> None:
    reader = build_reader(BLANK="")
    assert reader.read_optional_text("BLANK") is None
    assert reader.read_optional_text("MISSING") is None


def test_read_secret_wraps_value_without_exposing_it_in_repr() -> None:
    secret = build_reader(KEY="credential-value").read_secret("KEY")
    assert secret is not None
    assert secret.get_secret_value() == "credential-value"
    assert "credential-value" not in repr(secret)


def test_read_secret_returns_none_when_missing() -> None:
    assert build_reader().read_secret("KEY") is None


def test_require_secret_raises_settings_error_naming_variable_when_missing() -> None:
    with pytest.raises(SettingsError) as raised:
        build_reader().require_secret("KEY")
    assert raised.value.variable_name == "KEY"


def test_read_url_accepts_http_and_https_addresses() -> None:
    reader = build_reader(
        PLAIN="http://models.invalid", SECURE="https://models.invalid"
    )
    assert reader.read_url("PLAIN") == "http://models.invalid"
    assert reader.read_url("SECURE") == "https://models.invalid"
    assert reader.read_url("MISSING") is None


@pytest.mark.parametrize(
    "address", ["models.invalid", "ftp://models.invalid", "http://"]
)
def test_read_url_rejects_malformed_address(address: str) -> None:
    with pytest.raises(SettingsError) as raised:
        build_reader(ADDRESS=address).read_url("ADDRESS")
    assert raised.value.variable_name == "ADDRESS"


def test_require_url_raises_settings_error_when_missing() -> None:
    with pytest.raises(SettingsError) as raised:
        build_reader().require_url("ADDRESS")
    assert raised.value.variable_name == "ADDRESS"


def test_read_int_parses_value_and_falls_back_to_default() -> None:
    reader = build_reader(COUNT=str(PARSED_COUNT))
    assert reader.read_int("COUNT", DEFAULT_COUNT, MINIMUM_COUNT) == PARSED_COUNT
    assert reader.read_int("MISSING", DEFAULT_COUNT, MINIMUM_COUNT) == DEFAULT_COUNT


@pytest.mark.parametrize("raw_value", ["abc", "1.5", "0", "11"])
def test_read_int_rejects_invalid_or_out_of_range_value(raw_value: str) -> None:
    with pytest.raises(SettingsError) as raised:
        build_reader(COUNT=raw_value).read_int(
            "COUNT", DEFAULT_COUNT, MINIMUM_COUNT, MAXIMUM_COUNT
        )
    assert raised.value.variable_name == "COUNT"


def test_read_int_error_does_not_contain_raw_value() -> None:
    with pytest.raises(SettingsError) as raised:
        build_reader(COUNT="leaky-value").read_int("COUNT", DEFAULT_COUNT, 1)
    assert "leaky-value" not in str(raised.value)
    assert raised.value.__cause__ is None


def test_read_positive_float_parses_value_and_falls_back_to_default() -> None:
    reader = build_reader(SECONDS=str(PARSED_SECONDS))
    assert reader.read_positive_float("SECONDS", DEFAULT_SECONDS) == PARSED_SECONDS
    assert reader.read_positive_float("MISSING", DEFAULT_SECONDS) == DEFAULT_SECONDS


@pytest.mark.parametrize("raw_value", ["abc", "0", "-1", "nan", "inf"])
def test_read_positive_float_rejects_invalid_value(raw_value: str) -> None:
    with pytest.raises(SettingsError) as raised:
        build_reader(SECONDS=raw_value).read_positive_float("SECONDS", DEFAULT_SECONDS)
    assert raised.value.variable_name == "SECONDS"


def test_read_optional_float_returns_none_when_missing() -> None:
    assert build_reader().read_optional_float("THRESHOLD") is None


def test_read_optional_float_parses_value() -> None:
    reader = build_reader(THRESHOLD=str(NEGATIVE_THRESHOLD))
    assert reader.read_optional_float("THRESHOLD") == NEGATIVE_THRESHOLD


def test_read_optional_float_rejects_non_number() -> None:
    with pytest.raises(SettingsError) as raised:
        build_reader(THRESHOLD="high").read_optional_float("THRESHOLD")
    assert raised.value.variable_name == "THRESHOLD"


@pytest.mark.parametrize("raw_value", ["true", "TRUE", "1", "yes", "on"])
def test_read_bool_accepts_true_words(raw_value: str) -> None:
    assert build_reader(FLAG=raw_value).read_bool("FLAG", default=False) is True


@pytest.mark.parametrize("raw_value", ["false", "False", "0", "no", "off"])
def test_read_bool_accepts_false_words(raw_value: str) -> None:
    assert build_reader(FLAG=raw_value).read_bool("FLAG", default=True) is False


def test_read_bool_uses_default_when_missing() -> None:
    assert build_reader().read_bool("FLAG", default=True) is True


def test_read_bool_rejects_unknown_word() -> None:
    with pytest.raises(SettingsError) as raised:
        build_reader(FLAG="maybe").read_bool("FLAG", default=False)
    assert raised.value.variable_name == "FLAG"


def test_read_enum_matches_value_ignoring_case() -> None:
    assert build_reader(COLOR="BLUE").read_enum("COLOR", Color, Color.RED) is Color.BLUE


def test_read_enum_uses_default_when_missing() -> None:
    assert build_reader().read_enum("COLOR", Color, Color.RED) is Color.RED


def test_read_enum_error_lists_allowed_values_but_not_given_value() -> None:
    with pytest.raises(SettingsError) as raised:
        build_reader(COLOR="leaky-value").read_enum("COLOR", Color, Color.RED)
    assert raised.value.variable_name == "COLOR"
    assert "red" in raised.value.reason
    assert "blue" in raised.value.reason
    assert "leaky-value" not in str(raised.value)


def test_read_postgres_url_accepts_both_postgres_schemes_as_a_secret() -> None:
    reader = build_reader(
        LONG="postgresql://user:pw@host:5432/db", SHORT="postgres://host/db"
    )
    long_url = reader.read_postgres_url("LONG")
    assert long_url is not None
    assert long_url.get_secret_value() == "postgresql://user:pw@host:5432/db"
    assert "pw@host" not in repr(long_url)
    short_url = reader.read_postgres_url("SHORT")
    assert short_url is not None
    assert short_url.get_secret_value() == "postgres://host/db"


def test_read_postgres_url_returns_none_when_missing_or_blank() -> None:
    reader = build_reader(BLANK="  ")
    assert reader.read_postgres_url("MISSING") is None
    assert reader.read_postgres_url("BLANK") is None


@pytest.mark.parametrize(
    "address",
    ["host:5432/db", "mysql://host/db", "http://host/db", "POSTGRESQL://host/db"],
)
def test_read_postgres_url_rejects_other_addresses_without_echoing_them(
    address: str,
) -> None:
    with pytest.raises(SettingsError) as raised:
        build_reader(ADDRESS=address).read_postgres_url("ADDRESS")
    assert raised.value.variable_name == "ADDRESS"
    assert address not in str(raised.value)
    assert "postgresql://" in raised.value.reason


def test_require_postgres_url_raises_settings_error_when_missing() -> None:
    with pytest.raises(SettingsError) as raised:
        build_reader().require_postgres_url("ADDRESS")
    assert raised.value.variable_name == "ADDRESS"


def test_require_postgres_url_returns_the_address_when_present() -> None:
    url = build_reader(ADDRESS="postgresql://host/db").require_postgres_url("ADDRESS")
    assert url.get_secret_value() == "postgresql://host/db"
