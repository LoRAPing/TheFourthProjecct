import math
from collections.abc import Mapping
from enum import StrEnum
from urllib.parse import urlsplit

from pydantic import SecretStr

from kant4.util.errors import SettingsError
from kant4.util.settings import MAX_PROBABILITY, MIN_PROBABILITY

TRUE_WORDS = frozenset({"true", "1", "yes", "on"})
FALSE_WORDS = frozenset({"false", "0", "no", "off"})
ALLOWED_URL_SCHEMES = frozenset({"http", "https"})
POSTGRES_URL_PREFIXES = ("postgresql://", "postgres://")
REDIS_URL_PREFIXES = ("redis://", "rediss://")


def check_number_range(
    name: str, value: float, minimum: float, maximum: float | None
) -> None:
    if value < minimum:
        raise SettingsError(name, f"{minimum} 이상이어야 한다")
    if maximum is not None and value > maximum:
        raise SettingsError(name, f"{maximum} 이하여야 한다")


def parse_finite_float(name: str, raw_value: str) -> float:
    try:
        value = float(raw_value)
    except ValueError:
        raise SettingsError(name, "숫자여야 한다") from None
    if not math.isfinite(value):
        raise SettingsError(name, "유한한 숫자여야 한다")
    return value


def check_http_url(name: str, raw_value: str) -> str:
    parts = urlsplit(raw_value)
    if parts.scheme not in ALLOWED_URL_SCHEMES or not parts.netloc:
        raise SettingsError(name, "http:// 또는 https:// 로 시작하는 주소여야 한다")
    return raw_value


def check_postgres_url(name: str, raw_value: str) -> str:
    if not raw_value.startswith(POSTGRES_URL_PREFIXES):
        raise SettingsError(
            name, "postgresql:// 또는 postgres:// 로 시작하는 주소여야 한다"
        )
    return raw_value


def check_redis_url(name: str, raw_value: str) -> str:
    if not raw_value.startswith(REDIS_URL_PREFIXES):
        raise SettingsError(name, "redis:// 또는 rediss:// 로 시작하는 주소여야 한다")
    return raw_value


class EnvironmentReader:
    def __init__(self, environ: Mapping[str, str]) -> None:
        self._environ = environ

    def read_exact_text(self, name: str, default: str) -> str:
        value = self._environ.get(name)
        if value is None or not value.strip():
            return default
        return value

    def read_text_allowing_empty(self, name: str, default: str) -> str:
        value = self._environ.get(name)
        if value is None:
            return default
        return value if value.strip() else ""

    def read_text(self, name: str, default: str) -> str:
        return self.read_exact_text(name, default).strip()

    def read_optional_text(self, name: str) -> str | None:
        value = self.read_text(name, "")
        return value or None

    def read_secret(self, name: str) -> SecretStr | None:
        value = self.read_optional_text(name)
        return None if value is None else SecretStr(value)

    def require_secret(self, name: str) -> SecretStr:
        secret = self.read_secret(name)
        if secret is None:
            raise SettingsError(name, "값이 필요하다")
        return secret

    def read_url(self, name: str) -> str | None:
        value = self.read_optional_text(name)
        return None if value is None else check_http_url(name, value)

    def require_url(self, name: str) -> str:
        url = self.read_url(name)
        if url is None:
            raise SettingsError(name, "값이 필요하다")
        return url

    def read_postgres_url(self, name: str) -> SecretStr | None:
        value = self.read_optional_text(name)
        return None if value is None else SecretStr(check_postgres_url(name, value))

    def require_postgres_url(self, name: str) -> SecretStr:
        url = self.read_postgres_url(name)
        if url is None:
            raise SettingsError(name, "값이 필요하다")
        return url

    def read_redis_url(self, name: str) -> SecretStr | None:
        value = self.read_optional_text(name)
        return None if value is None else SecretStr(check_redis_url(name, value))

    def require_redis_url(self, name: str) -> SecretStr:
        url = self.read_redis_url(name)
        if url is None:
            raise SettingsError(name, "값이 필요하다")
        return url

    def read_int(
        self, name: str, default: int, minimum: int, maximum: int | None = None
    ) -> int:
        raw_value = self.read_optional_text(name)
        if raw_value is None:
            return default
        try:
            value = int(raw_value)
        except ValueError:
            raise SettingsError(name, "정수여야 한다") from None
        check_number_range(name, value, minimum, maximum)
        return value

    def read_positive_float(self, name: str, default: float) -> float:
        raw_value = self.read_optional_text(name)
        if raw_value is None:
            return default
        value = parse_finite_float(name, raw_value)
        if value <= 0:
            raise SettingsError(name, "0 보다 커야 한다")
        return value

    def read_probability(self, name: str, default: float) -> float:
        raw_value = self.read_optional_text(name)
        if raw_value is None:
            return default
        value = parse_finite_float(name, raw_value)
        check_number_range(name, value, MIN_PROBABILITY, MAX_PROBABILITY)
        return value

    def read_optional_float(self, name: str) -> float | None:
        raw_value = self.read_optional_text(name)
        return None if raw_value is None else parse_finite_float(name, raw_value)

    def read_bool(self, name: str, default: bool) -> bool:
        raw_value = self.read_optional_text(name)
        if raw_value is None:
            return default
        word = raw_value.lower()
        if word in TRUE_WORDS:
            return True
        if word in FALSE_WORDS:
            return False
        raise SettingsError(name, "true 또는 false 여야 한다")

    def read_enum[EnumT: StrEnum](
        self, name: str, enum_type: type[EnumT], default: EnumT
    ) -> EnumT:
        raw_value = self.read_optional_text(name)
        if raw_value is None:
            return default
        for member in enum_type:
            if member.value.lower() == raw_value.lower():
                return member
        allowed_values = ", ".join(member.value for member in enum_type)
        raise SettingsError(name, f"허용 값: {allowed_values}")
